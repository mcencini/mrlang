"""Whole solves a few places at a time, along any axis that no factor looks along, by a
rule of the factors (runtime/common/cut.h) and not by the kind of product."""

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _items, _places
from mrlang._linop import FFT, Diagonal, Gradient, RealPart
from test_one_place import _complex, _product

CPU = torch.device("cpu")


def _swapped(seed: int, kernels: bool = False):
    """An operator whose places lie along an axis in the middle or at the end, with
    coil maps or with ``kernels`` that they are made from."""
    g = torch.Generator().manual_seed(seed)

    def some(low, high):
        return int(torch.randint(low, high, (1,), generator=g))

    shape = [2 * some(3, 9) + some(0, 2) for _ in range(3)]
    axis, coils = some(0, 3), some(1, 5)
    full = (coils, *shape)
    C = mr.Coils(_complex(full, g), shape)
    if kernels:
        size = [some(1, min(n, 9) + 1) for n in shape]
        scale = 0.5 + torch.rand(shape, generator=g) if some(0, 2) else None
        over = float(some(1, 3))
        C = mr.CoilKernels(_complex((coils, *size), g), shape, over, scale)
    axes = tuple(a - 3 for a in range(3) if a != axis)
    F = FFT(full, axes=axes, centred=bool(some(0, 2)))
    pattern = [1 if a == axis and some(0, 2) else n for a, n in enumerate(shape)]
    M = Diagonal(torch.rand(pattern, generator=g), full)
    # There and back again is nothing.  A centred transform with an odd length has
    # phases on both sides that vary along all axes: refused.
    phases = F.centered and any(n % 2 for n in shape)
    if pattern[axis] == 1 and not phases and some(0, 2):
        F = FFT(full, axes=(-3, -2, -1), centred=F.centered)
    right = F @ C
    if some(0, 2):
        right = right @ Diagonal(_complex(shape, g), shape)
    if some(0, 2):
        right = right @ RealPart(shape, shape[0])
    return right.H @ M @ right, _complex(shape, g), axis, g


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("kernels", [False, True])
def test_a_few_places_alone_are_the_product_there(seed, kernels, monkeypatch):
    if seed % 2 or kernels:
        monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)  # however small they are
        op, x, axis, g = _swapped(seed, kernels)
    else:
        op, x = _product(seed)
        axis, g = 0, torch.Generator().manual_seed(seed)
    passes = _composed.composed(op, CPU)
    if not isinstance(passes, _composed.Composed):
        pytest.skip(passes)
    count = op.ishape[axis]
    size = int(torch.randint(1, count + 1, (1,), generator=g))
    few = _composed.few(passes, axis, size)
    assert few is not None
    want = passes._apply_native(x)
    for first in {0, (count - size) // 2, count - size}:
        given = x.narrow(axis, first, size).contiguous()
        got = few.at(first)._apply_native(given.movedim(axis, few.axis))
        there = want.narrow(axis, first, size).movedim(axis, few.axis)
        there = there.reshape(got.shape)
        assert (got - there).norm() <= 2e-6 * there.norm() + 1e-30


def test_axes_that_a_factor_looks_along_are_refused():
    op, _, axis, _ = _swapped(1)
    passes = _composed.composed(op, CPU)
    for a in range(3):
        assert (_composed.few(passes, a, 2) is not None) == (a == axis)


def _phased(shape=(12, 14, 10), coils=3, seed=0, varies=True):
    """A phase before the maps, a pattern of its own at every place of the readout: no
    kind of product that _layout.py knows."""
    g = torch.Generator().manual_seed(seed)
    full = (coils, *shape)
    pattern = shape if varies else (*shape[:2], 1)
    M = Diagonal((torch.rand(pattern, generator=g) > 0.4).float(), full)
    F = FFT(full, axes=(-3, -2))
    phase = torch.polar(torch.ones(shape), torch.randn(shape, generator=g))
    A = F @ mr.Coils(_complex(full, g), shape) @ Diagonal(phase, shape)
    return A.H @ M @ A, _complex(shape, g)


@pytest.mark.parametrize("size", [1, 3, 4])
def test_a_solve_takes_a_few_places_after_others(size, monkeypatch):
    N, b = _phased()
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.cg(N, b, iters=40, lam=0.3)
    monkeypatch.setenv("MRLANG_PLACES", str(size) if size > 1 else "1")
    parts = _places.plan(N, [], b, CPU, 12, 4)
    if size > 1:
        assert isinstance(parts, _items.Items) and parts.few is not None
        assert parts.found.axes == (2,) and parts.size == size
    got = mr.cg(N, b, iters=40, lam=0.3)
    assert (got - want).norm() <= 1e-3 * want.norm()


def test_a_prior_along_the_places_keeps_them_together(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "2")
    N, b = _phased()
    assert (
        _places.plan(N, [mr.priors.TotalVariation((0, 1, 2), 0.1)], b, CPU, 12, 4)
        is None
    )
    assert _places.plan(N, [], b, CPU, 12, 4, [Gradient(b.shape, (2,))]) is None
    assert _places.plan(N, [], b, CPU, 12, 4, [Gradient(b.shape, (0, 1))]) is not None


@pytest.mark.parametrize("prior", ["l1", "tv"])
def test_a_whole_solver_takes_a_few_places_after_others(prior, monkeypatch):
    N, b = _phased()
    lam = 0.02 * float(b.abs().max())
    p = {
        "l1": lambda: mr.priors.L1(lam),
        "tv": lambda: mr.priors.TotalVariation((-3, -2), lam),
    }[prior]
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.admm(N, b, [p()], iters=12)
    monkeypatch.setenv("MRLANG_PLACES", "5")
    got = mr.admm(N, b, [p()], iters=12)
    assert (got - want).norm() <= 2e-3 * want.norm()
