"""Decimation after fine-grid extension, including the transposed sampling."""

import itertools
import sys

import mrlang as mr
import pytest
import torch
from mrlang._stencil import stencil
from test_stencil import compiler  # noqa: F401
from test_stencil_products import _index


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("fine, steps", [((5, 7), (2, 3)), ((1, 5, 4), (7, 2, 3))])
@pytest.mark.parametrize("varying", [False, True])
def test_sampled_products(fine, steps, varying):
    rng = torch.Generator().manual_seed(928)
    rank = len(fine)
    # First extend each sample on the original grid, then select every
    # steps[a]-th output, including the incomplete final block.
    axes = [range(0, n, s) for n, s in zip(fine, steps, strict=True)]
    small = tuple(map(len, axes))
    offsets = [(0, 0, 0), (3, -2, 1), (-9, 8, -2)]
    factor_offsets = [(-1, -3, 0), (1, 0, 0), (0, 2, -1)]
    offsets = [d[:rank] for d in offsets]
    factor_offsets = [d[:rank] for d in factor_offsets]
    opts = dict(
        offsets=offsets,
        factor_offsets=factor_offsets,
        periodic=(False, True, False)[:rank],
        clamp=(True, False, False)[:rank],
        strides=steps,
    )

    def direct(x, w, z):
        output = []
        for p, anchor in zip(
            itertools.product(*(range(n) for n in small)),
            itertools.product(*axes),
            strict=True,
        ):
            value = x.new_zeros(())
            for i, (d, e) in enumerate(zip(offsets, factor_offsets, strict=True)):
                q, r = _index(anchor, d, fine), _index(anchor, e, fine)
                if q is not None and r is not None:
                    coeff = w[(i, *p)] if varying else w[i]
                    value = value + coeff * x[q] * z[r]
            output.append(value)
        return torch.stack(output).view(small)

    def apply(x, w, z):
        return stencil(x, w, factor=z, **opts)

    x, z = (
        torch.randn(fine, dtype=torch.complex128, generator=rng, requires_grad=True)
        for _ in range(2)
    )
    w = torch.randn(
        (3, *small) if varying else (3,),
        generator=rng,
        requires_grad=True,
        dtype=torch.float64 if varying else x.dtype,
    )
    args = (x, w, z)
    got, expected = apply(*args), direct(*args)
    torch.testing.assert_close(got, expected)
    y = torch.randn(small, dtype=x.dtype, generator=rng)
    grads = torch.autograd.grad(got, args, y)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, args, y))
    back = stencil(y, w, factor=z, input_spatial=fine, adjoint=True, **opts)
    torch.testing.assert_close(back, grads[0])
    directions = tuple(torch.randn(v.shape, dtype=v.dtype, generator=rng) for v in args)
    _, tangent = torch.func.jvp(apply, args, directions)
    torch.testing.assert_close(tangent, torch.func.jvp(direct, args, directions)[1])
    torch.testing.assert_close(
        (y.conj() * tangent).real.sum(),
        sum((g.conj() * v).real.sum() for g, v in zip(grads, directions, strict=True)),
    )


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_odd_haar_bundle(tmp_path, monkeypatch):
    # Two-tap orthonormal analysis, zero exterior at the unmatched tail.
    opts = dict(
        channels=(1, 2),
        offsets=[(0,), (1,), (0,), (1,)],
        periodic=[False],
        routes=[(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 1)],
        strides=(2,),
        input_spatial=(7,),
    )
    x = torch.arange(7, dtype=torch.float64).view(1, 7).requires_grad_()
    w = torch.tensor([1.0, -1.0], dtype=x.dtype).div(2**0.5).requires_grad_()
    with mr.build_stencils(tmp_path / "haar"):
        stencil(x, w, **opts)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "haar"):
        y = stencil(x, w, **opts)
        pairs = torch.nn.functional.pad(x, (0, 1)).reshape(4, 2)
        lo, hi = pairs.T
        expected = torch.stack((w[0] * (lo + hi), w[0] * lo + w[1] * hi))
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(stencil(y, w, adjoint=True, **opts), x)
        torch.testing.assert_close(
            torch.autograd.grad(y.square().sum(), (x, w)),
            torch.autograd.grad(expected.square().sum(), (x, w)),
        )


@pytest.mark.usefixtures("compiler")
def test_strided_zero_shift_and_extreme_clamp():
    x = torch.arange(5, dtype=torch.float64)
    w = x.new_ones(1)
    opts = dict(offsets=[(0,)], periodic=[False], strides=(2,))
    y = stencil(x, w, **opts)
    torch.testing.assert_close(y, x[::2])
    expected = torch.zeros_like(x)
    expected[::2] = y
    torch.testing.assert_close(
        stencil(y, w, input_spatial=(5,), adjoint=True, **opts), expected
    )
    opts = dict(
        offsets=[(-(2**63),)],
        periodic=[False],
        clamp=[True],
        strides=(2**63 - 1,),
        input_spatial=(5,),
    )
    torch.testing.assert_close(stencil(x, w, **opts), x[:1])
    torch.testing.assert_close(
        stencil(w, w, adjoint=True, **opts), x.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    )


def test_stride_validation():
    x = torch.ones(3)
    w = torch.ones(1)
    for opts in (
        dict(strides=(-1,)),
        dict(strides=(0,)),
        dict(strides=(2, 3)),
        dict(strides=(2,), adjoint=True),
        dict(strides=(2,), input_spatial=(7,), adjoint=True),
        dict(strides=(2,), input_spatial=(5,)),
        dict(input_spatial=(0,)),
    ):
        with pytest.raises(ValueError):
            stencil(x, w, [(1,)], [True], **opts)
    with pytest.raises(ValueError, match="output_spatial"):
        stencil(x, torch.ones(1, 3), [(1,)], [True], strides=(2,))
