"""The committed places of overlapping fixed-width tiles share one tolerance."""

import math
import random
from types import SimpleNamespace

import mrlang as mr
import pytest
import torch
from mrlang import _each, _items, _native, _places

TOL = 1e-3
LAM = 0.2


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def problem(seed, count, axis=0, repeated=False, frames=False):
    g = torch.Generator().manual_seed(seed)
    shape = [8, 10] if frames else [8, 10, 12]
    if not frames:
        shape[axis] = count
        if repeated:
            shape = [5, 8, 10]  # 933025: repeated independent readout places
    map_shape = list(shape)
    if repeated:
        map_shape[axis] = 1
    maps = torch.randn(3, *map_shape, dtype=torch.complex64, generator=g)
    if repeated:
        maps = maps.expand(3, *shape).contiguous()
    if frames:
        mask = (torch.rand(count, *shape, generator=g) < 0.6).float()
        A = mr.Sense(maps, (count, *shape), mask=mask)
    else:
        mask_shape = [1 if i == axis else n for i, n in enumerate(shape)]
        mask = (torch.rand(*mask_shape, generator=g) < 0.6).float()
        A = mr.Sense(maps, mask=mask)
    b_shape = list(A.ishape)
    if repeated:
        b_shape[axis] = 1
    b = torch.randn(*b_shape, dtype=torch.complex64, generator=g)
    if repeated:
        b = b.expand(A.ishape).contiguous()
    return A, b, maps, mask


def relative_residual(x, b, maps, mask, frames=False):
    """Independent double precision centred SENSE normal, including lambda."""
    m = maps.cdouble()
    if frames:
        m = m[:, None]
    axes = (-2, -1) if frames else (-3, -2, -1)
    y = m * x.cdouble()
    k = torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(y, dim=axes), dim=axes, norm="ortho"),
        dim=axes,
    )
    coil = torch.fft.fftshift(
        torch.fft.ifftn(
            torch.fft.ifftshift(k * mask, dim=axes), dim=axes, norm="ortho"
        ),
        dim=axes,
    )
    r = (m.conj() * coil).sum(0) + LAM * x.cdouble() - b.cdouble()
    return float(r.norm() / b.cdouble().norm())


def native_solver(monkeypatch, b):
    if _native.library(b) is None:
        pytest.skip("needs native solvers")
    calls = []
    solve = _each.solve

    def seen(*args, **kwargs):
        got = solve(*args, **kwargs)
        calls.append((type(args[0]), args[0].count, args[0].size, got is not None))
        return got

    monkeypatch.setattr(_each, "solve", seen)
    return calls


def test_native_tail_meets_requested_tolerance(monkeypatch):
    # Before the fix the tail received twice the requested relative tolerance;
    # all five planes together were 1.23924 times farther than requested.
    A, b, maps, mask = problem(933025, 5, repeated=True)
    calls = native_solver(monkeypatch, b)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    x = mr.cg(A.N, b, lam=LAM, tol=TOL, iters=100, check=1)
    assert calls == [(_places.Places, 5, 4, True)]
    assert relative_residual(x, b, maps, mask) <= 1.01 * TOL


@pytest.mark.parametrize("frames", [False, True])
def test_python_fallback_shares_only_the_committed_prefix(monkeypatch, frames):
    A, b, maps, mask = problem(933026, 5, frames=frames)
    if _native.library(b) is None:
        pytest.skip("needs native planner")
    monkeypatch.setenv("MRLANG_PLACES", "4")
    parts = _places.plan(A.N, [], b, b.device, 100, 4)
    expected_type = _items.Items if frames else _places.Places
    assert type(parts) is expected_type and parts.count % parts.size != 0
    monkeypatch.setenv("MRLANG_PLACES", "0")  # actually run one fallback part at a time
    grants = []
    whole = float(b.norm())

    def run(normal, rhs, _, x0, tol):
        grants.append((tol * float(rhs.norm()) / (TOL * whole)) ** 2)
        return mr.cg(normal, rhs, x0=x0, lam=LAM, tol=tol, iters=150, check=1)

    x = parts.solve(run, tol=TOL)
    starts = parts.starts()
    wanted = [
        (end - start) / parts.count
        for start, end in zip(starts, [*starts[1:], parts.count], strict=True)
    ]
    assert grants == pytest.approx(wanted, abs=1e-7)
    assert sum(grants) == pytest.approx(1.0, abs=1e-7)
    assert relative_residual(x, b, maps, mask, frames) <= 1.01 * TOL


def test_recorded_part_budget_partition():
    # The recorded forward/backward part calls the same budget helper. Exercise
    # every tail shape and overlap, with unequal local norms.
    g = torch.Generator().manual_seed(933027)
    for count in range(2, 20):
        x = torch.randn(count, 7, dtype=torch.complex128, generator=g)
        whole = float(x.norm())
        for size in range(1, count + 1):
            parts = SimpleNamespace(count=count, size=size)
            last = count - size
            starts = [*range(0, last, size), last]
            grants = 0.0
            for first, after in zip(starts, [*starts[1:], count], strict=True):
                b = x[first : first + size].clone()
                # In a recorded pull the next part owns the overlapping cotangent.
                b[after - first :] = 0
                tol = _items.limit(parts, first, TOL, whole, b)
                grants += (tol * float(b.norm()) / (TOL * whole)) ** 2
            assert math.isclose(grants, 1.0, rel_tol=1e-12)
    z = torch.zeros(3, 5, dtype=torch.complex64)
    assert _items.limit(SimpleNamespace(count=5, size=3), 2, TOL, 1, z) == TOL
    assert _items.limit(SimpleNamespace(count=5, size=3), 0, 0, 1, z) == 0


def test_fresh_tail_solves(monkeypatch):
    # Small actual solves over different axes, maps, masks, frames, widths and
    # starts; relative tolerance checked in complex128, not against another CG.
    calls = native_solver(monkeypatch, torch.empty(1, dtype=torch.complex64))
    for seed in range(934000, 934256):
        r = random.Random(seed)
        width = r.randrange(2, 6)
        count = r.randrange(width + 1, width * 3 + 1)
        if count % width == 0:
            count += 1
        frames = seed % 4 == 0
        A, b, maps, mask = problem(seed, count, r.randrange(3), frames=frames)
        tol = TOL if seed % 3 else 1e-4
        x0 = b * 0.1 if seed % 2 else None
        monkeypatch.setenv("MRLANG_PLACES", str(width))
        calls.clear()
        x = mr.cg(A.N, b, x0=x0, lam=LAM, tol=tol, iters=150, check=1)
        assert any(p[1] == count and p[3] for p in calls), (seed, calls)
        assert relative_residual(x, b, maps, mask, frames) <= 1.01 * tol, seed
