"""Applying a solver's layout to the list before its arrays have addresses."""

from itertools import permutations

import pytest
import torch
from test_places import _problem

import mrlang as mr
from mrlang import _call, _loops, _native

pytestmark = pytest.mark.skipif(
    _call.extension() is None, reason="needs native solver lists"
)


def gradient(shape, *, masks=(0, 0), checked=0, room=()):
    return _loops._gradient(shape, room, checked, True, (1, 1, 4), 0, masks)


def test_native_permutations():
    for shape in [(5,), (3, 7), (3, 2, 7), (3, 2, 7, 5)]:
        image = torch.empty(shape, device="meta")
        for order in permutations(range(len(shape))):
            for size in (1, shape[order[0]]):
                step = gradient(shape)
                tile, extents, src, dst = step.by_places(order, size)
                view = image.permute(order)[:size]
                assert tile == tuple(view.shape)
                axes = (0, *range(5 - len(shape), 4))
                assert tuple(extents[a] for a in axes) == tile
                assert tuple(src[a] for a in axes) == view.stride()
                assert (
                    tuple(dst[a] for a in axes)
                    == torch.empty(tile, device="meta").stride()
                )
                assert all(
                    extents[a] == 1 and src[a] == dst[a] == 0
                    for a in set(range(4)) - set(axes)
                )
                # Includes all intermediates as well as inputs, starts and outputs.
                assert step.key() == gradient(tile).key()


@pytest.mark.parametrize(
    "order,size",
    [
        ((0, 1, 1), 2),
        ((1, 2), 1),
        ((-1, 1, 2), 1),
        ((1, 2, 3), 1),
        ((2, 0, 1), 0),
        ((1, 0, 2), 6),
    ],
)
def test_bad_partition_preserves_step(order, size):
    step = gradient((3, 5, 7))
    before = step.key()
    assert step.by_places(order, size) is None
    assert step.key() == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"checked": 2},
        {"masks": None},
        {"masks": (4, 0)},
        {"masks": (0, 4)},
        {"room": (20,)},
    ],
)
def test_coupled_or_unknown_unchanged(kwargs):
    step = gradient((3, 5, 7), **kwargs)
    before = step.key()
    assert step.by_places((2, 1, 0), 2) is None
    assert step.key() == before


def test_solve_inside_step_stays_whole():
    step = _call.extension().Step()
    shape = (3, 5, 7)
    b = step.array(shape)
    step.system(0, 1, (), 0.0, 0.0, 6, False)
    step.mixes(0, 0)
    x = step.add(_loops.SOLVE, ((1.0, -1, b),), 0, (1.0, 0), 0, shape, False)
    y = step.add(_loops.SUM, ((2.0, -1, x),), -1, (1.0, -1), 0, shape, False)
    step.finish((y,), (), -1, False)
    assert step.by_places((0, 1, 2), 2) is None


@pytest.mark.parametrize("kind", ["cg", "fista", "pogm"])
@pytest.mark.parametrize("axis,rank", [(0, 0), (2, 0), (1, 2), (2, 2)])
@pytest.mark.parametrize("started", [True, False])
def test_native_solver_carries(monkeypatch, kind, axis, rank, started):
    """Nonleading and uneven cuts, grouped prior, and stacked right sides."""
    monkeypatch.setenv("MRLANG_HALVES", "0")
    E, rhs, *_ = _problem(rank, axis, (7, 8, 11))
    b = torch.stack([rhs, 0.4 * rhs]).transpose(-2, -1).contiguous().transpose(-2, -1)
    start = 0.13 * b if started else None
    original = b.clone()
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        descriptor = pack(places, *args)
        if getattr(places, "placed", None) is not None:
            tile = places.placed
            assert tuple(descriptor.shape) == tile.shape
            assert tuple(descriptor.stride) == tile.stride
            assert tuple(descriptor.near) == tile.near
            assert tuple(places.like.shape) == tile.image
            seen.append(tile.image)
        return descriptor

    monkeypatch.setattr(_native, "parts_of", observe)

    def run():
        if kind == "cg":
            return mr.cg(E.N, b, lam=0.5, x0=start, iters=24, check=2, tol=1e-5)
        p = mr.priors.L1(0.025, joint_axes=(-4,) if rank else ())
        pqr = "optimized" if kind == "pogm" else (1.0, 1.0, 4.0)
        return mr.fista(E.N, b, p, x0=start, iters=7, pqr=pqr, step=0.02)

    monkeypatch.setenv("MRLANG_PLACES", "3")
    result = run()
    assert len(seen) == 1 and seen[0][0] == 3
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    previous = run()
    assert len(seen) == 1
    torch.testing.assert_close(result, previous, atol=0, rtol=0)
    assert torch.equal(original, b)
    if started:
        assert torch.equal(start, 0.13 * original)
    if kind != "cg":
        monkeypatch.setenv("MRLANG_PLACES", "0")
        whole = run()
        assert (result - whole).norm() <= 4e-6 * whole.norm()
    else:
        residual = torch.stack([E.N(x) + 0.5 * x for x in result]) - b
        assert residual.norm() <= 1.1e-5 * b.norm()


def test_multishot_layout_and_stopping_guard(monkeypatch):
    """The sum shares the same spatial layout even when every shot has its own phase."""
    g = torch.Generator().manual_seed(151)
    shape = (7, 9, 11)
    maps = torch.randn(3, *shape, generator=g, dtype=torch.complex64)
    phases = torch.polar(torch.ones(2, *shape), 6 * torch.rand(2, *shape, generator=g))
    masks = (torch.rand(2, *shape[:2], 1, generator=g) < 0.6).float()
    shots = [
        mr.Sense(maps, mask=k) @ mr.Diagonal(p, shape)
        for k, p in zip(masks, phases, strict=True)
    ]
    n = mr.stack(shots).N
    b = torch.randn(*shape, generator=g, dtype=torch.complex64)
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        seen.append(places.placed is not None)
        return pack(places, *args)

    monkeypatch.setattr(_native, "parts_of", observe)
    monkeypatch.setenv("MRLANG_HALVES", "0")
    monkeypatch.setenv("MRLANG_PLACES", "3")

    def run(tol):
        return mr.fista(n, b, mr.priors.L2(0.1), iters=6, step=0.01, tol=tol)

    parts = run(0)
    assert seen == [True]
    run(1e-4)
    assert seen == [True, False]
    monkeypatch.setenv("MRLANG_PLACES", "0")
    torch.testing.assert_close(parts, run(0), atol=1e-6, rtol=4e-6)
