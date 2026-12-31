"""Bundle planning for independent per-factor omissions."""

import itertools
import random
import sys

import mrlang as mr
import pytest
import torch
from mrlang import _runtime, _stencil
from mrlang._stencil import _Spec, stencil
from test_stencil import compiler  # noqa: F401


def _spec(rows):
    n = len(rows[0])
    return _Spec(
        shape=(7,),
        dtype=torch.float64,
        weight_shape=(n,),
        weight_dtype=torch.float64,
        offsets=((0,),) * n,
        periodic=(True,),
        clamp=(False,),
        output_shape=(7,),
        routes=(),
        factor_offsets=tuple(((i + 1,),) * n for i in range(len(rows))),
        strides=(),
        factor_shapes=((7,),) * len(rows),
        factor_channels=rows,
    )


def _independent(n):
    # Term i omits just factor i. The last term uses every factor.
    return _spec(
        tuple(tuple(-1 if i == t else 0 for t in range(n + 1)) for i in range(n))
    )


@pytest.mark.parametrize("factors, expected", [(2, 16), (4, 50), (8, 126), (12, 234)])
def test_form_counts(factors, expected):
    spec = _independent(factors)
    # Distinct shifts make every transposed factor form different.
    forms = _stencil._bundle_forms({spec}, None)
    assert len(forms) == expected
    # Recording additional partials must not generate extra forms.
    observed = {spec, _stencil._partial(spec, 3)}
    assert _stencil._bundle_forms(observed, None) == forms


def test_disjoint_intersections_need_no_zero_kernel():
    spec = _spec(((0, -1), (-1, 0), (-1, -1)))
    # Full primal + field/weight adjoints, and four forms per singleton.
    assert len(_stencil._bundle_forms({spec}, None)) == 11


def test_plan_covers_all_intersections():
    rng = random.Random(947)
    for _ in range(100):
        count, terms = rng.randrange(1, 9), rng.randrange(1, 12)
        rows = tuple(
            tuple(rng.choice((0, -1)) for _ in range(terms)) for _ in range(count)
        )
        spec = _spec(rows)
        masks = _stencil._bundle_masks(spec)
        assert 0 not in masks
        slots = sum(
            3
            + sum(
                all(c >= 0 or not mask & (1 << t) for t, c in enumerate(row))
                for row in rows
            )
            for mask in masks
        )
        assert slots <= (3 + count) * (1 + count + terms)
        for use in itertools.product((False, True), repeat=count):
            wanted = {
                t
                for t in range(terms)
                if all(
                    row[t] != -1
                    for row, selected in zip(rows, use, strict=True)
                    if selected
                )
            }
            bits = sum(1 << t for t in wanted)
            if not bits or bits in masks:
                continue
            assert sum(use) >= 2
            parts = [run for run in _stencil._runs(spec) if run & bits]
            assert set(parts) <= masks
            assert sum(parts) == bits


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_bounded_mixed_replay(tmp_path, monkeypatch):
    rng = torch.Generator().manual_seed(947)

    def draw(n):
        return torch.randn(n, dtype=torch.float64, generator=rng, requires_grad=True)

    spec = _independent(4)

    def apply(x, w, *z):
        return stencil(
            x,
            w,
            spec.offsets,
            spec.periodic,
            factors=list(zip(z, spec.factor_offsets, strict=True)),
            factor_channels=[
                [None if c < 0 else c for c in row] for row in spec.factor_channels
            ],
        )

    def direct(x, w, *z):
        terms = []
        for t, coefficient in enumerate(w):
            value = x * coefficient
            for i, factor in enumerate(z):
                if t != i:
                    value = value * factor.roll(-i - 1)
            terms.append(value)
        return sum(terms)

    args = (draw(7), draw(5), *(draw(7) for _ in range(4)))
    rejected = tmp_path / "too-small"
    with (
        pytest.raises(ValueError, match="max_forms=49"),
        mr.build_stencils(rejected, max_forms=49),
    ):
        apply(*args)
    assert not rejected.exists()
    directory = tmp_path / "bounded"
    with mr.build_stencils(directory, max_forms=50):
        apply(*args)

    # Count the actual native calls in a split derivative. Refuse any
    # attempt to consult the ordinary catalog, even with a warm cache.
    groups = []
    kernel = _stencil._kernel

    def track(spec, missing):
        result = kernel(spec, missing)
        if isinstance(result, tuple):
            groups.append((missing, len(result)))
        return result

    monkeypatch.setattr(_stencil, "_kernel", track)
    monkeypatch.setenv("MRLANG_JIT", "0")
    monkeypatch.setattr(_runtime, "kernel", lambda *args: pytest.fail("catalog lookup"))
    args = tuple(draw(a.numel()) for a in args)
    directions = tuple(draw(a.numel()) for a in args)

    def mixed(fn):
        def first(*values):
            return torch.func.jvp(fn, values, directions)[1]

        return torch.func.jvp(first, args, tuple(x.flip(0) for x in args))[1]

    def reverse(fn):
        current = fn(*args)
        results = []
        for factor in args[2:]:
            (current,) = torch.autograd.grad(current.sum(), factor, create_graph=True)
            results.append(current)
        return results

    with mr.use_stencils(directory):
        torch.testing.assert_close(apply(*args), direct(*args))
        torch.testing.assert_close(
            torch.func.jvp(apply, args, directions),
            torch.func.jvp(direct, args, directions),
        )
        assert not groups
        torch.testing.assert_close(mixed(apply), mixed(direct))
        torch.testing.assert_close(reverse(apply), reverse(direct))
        assert (2, 3) in groups  # second JVP keeps three disjoint terms
        assert (4, 3) in groups  # transpose in the second factor
        assert (5, 2) in groups


@pytest.mark.parametrize("limit", [0, -1, True])
def test_bad_limit(tmp_path, limit):
    with (
        pytest.raises(ValueError, match="max_forms"),
        mr.build_stencils(tmp_path / "bad", max_forms=limit),
    ):
        pass
