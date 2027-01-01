"""A solve for a few places along the readout after the other
(mrlang/_places.py): the answer of the whole volume at once."""

import copy
import dataclasses
import gc
import math

import mrlang as mr
import pytest
import torch
from mrlang import (
    _choices,
    _coils,
    _composed,
    _counts,
    _items,
    _lattice,
    _layout,
    _linop,
    _places,
)
from mrlang._call import extension
from test_algebra import cplx, rel


@pytest.fixture(autouse=True)
def single_precision(monkeypatch):
    """Two ways to one image are compared to more digits than halves have."""
    monkeypatch.setenv("MRLANG_HALVES", "0")


P = mr.priors


def _problem(rank=0, axis=0, shape=(11, 16, 20)):
    """A volume with a pattern alike along ``axis``, and with ``rank`` a basis
    over 5 frames."""
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    size = [n if a != axis else 1 for a, n in enumerate(shape)]
    mask = (torch.rand(*((5,) if rank else ()), *size, generator=g) < 0.6).float()
    basis = None
    if rank:
        basis = torch.linalg.qr(torch.randn(5, rank, generator=g))[0].T.contiguous()
    E = mr.Sense(maps, mask=mask, basis=basis)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    b = E.H(E(x))
    lead = int(rank > 0)
    return E, b, tuple(lead + a for a in range(3) if a != axis), lead


@pytest.fixture
def both(monkeypatch):
    """``run()`` for the whole volume, and for ``size`` places at a time."""

    def compared(run, size):
        made, plan = [], _places.plan

        def seen(*args, **how):
            made.append(plan(*args, **how))
            return made[-1]

        monkeypatch.setattr(_places, "plan", seen)
        monkeypatch.setenv("MRLANG_PLACES", "0")
        whole = run()
        assert not any(made)
        monkeypatch.setenv("MRLANG_PLACES", str(size))
        parts = run()
        assert any(made)
        return whole, parts

    return compared


def _close(a, b, limit):
    assert a.shape == b.shape and a.is_contiguous() == b.is_contiguous()
    assert (a - b).norm() / a.norm() < limit


@pytest.mark.parametrize("size", [2, 30])
@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize(
    "how", [{}, {"overlapping": True}, {"window": 2}, {"average": True}]
)
@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_low_rank_blocks_within_the_slices(both, size, axis, scaled, how, solver):
    """The coefficients of a block of a slice across the readout: as many blocks as in
    the whole image give the weight, and all parts have the same random shifts."""
    E, b, flat, _ = _problem(3, axis)

    def run():
        weight = 0.3 if scaled else 2.0
        given = {k: v for k, v in how.items() if k != "average"}
        p = P.LocallyLowRank(flat, weight, (0,), block=4, scaled=scaled, **given)
        if "average" in how:
            other = P.LocallySparse(flat, 0.5, (0,), block=4, seed=2)
            p = P.Average(p, other, P.Wavelet(flat, 0.1, seed=3))
        if solver == "fista":
            return mr.fista(E.N, b, p, step=0.02, iters=6)
        return mr.admm(E.N, b, p, rho=0.5, iters=4, cg_iters=30, cg_tol=0)

    whole, parts = both(run, size)
    _close(whole, parts, 2e-5 if solver == "fista" else 2e-3)
    free = mr.fista(E.N, b, P.L1(0.0), step=0.02, iters=6)
    assert solver == "admm" or (free - whole).norm() > 0.05 * whole.norm()


@pytest.mark.parametrize("size", [2, 4, 30])
@pytest.mark.parametrize("rank, axis", [(0, 0), (0, 2), (3, 1), (3, 2)])
@pytest.mark.parametrize("prior", ["l1", "wavelet", "bound"])
def test_fista_takes_the_same_steps(both, size, rank, axis, prior):
    E, b, flat, lead = _problem(rank, axis)
    joint = (0,) if lead else ()

    def run():
        g = {
            "l1": lambda: P.L1(0.05, joint_axes=joint),
            "wavelet": lambda: P.Wavelet(flat, 0.05, joint_axes=joint, seed=4),
            "bound": lambda: P.NonNegative(),
        }[prior]()
        x0 = 0.1 * b if prior == "l1" else None
        first = mr.fista(E.N, b, g, step=0.02, iters=7, x0=x0)
        # The generator of the random shifts moved on as in one run.
        return torch.stack([first, mr.fista(E.N, b, g, step=0.02, iters=5)])

    _close(*both(run, size), 2e-6)


@pytest.mark.parametrize("solver", ["cg", "fista", "admm"])
@pytest.mark.parametrize("dtype", [torch.complex128, torch.float32, torch.float64])
@pytest.mark.parametrize("rank", [0, 2])
def test_maps_of_another_type(both, rank, dtype, solver):
    """Maps in double precision, or real, which C++ does not copy itself."""
    E, _, inside, _ = _problem(rank)
    given = E._factors()[-1].weights
    maps = given.reshape(len(given), *E.ishape[-3:])
    maps = (maps if dtype.is_complex else maps.abs()).to(dtype)
    g = torch.Generator().manual_seed(3)
    mask = (torch.rand(*((5,) if rank else ()), 1, 16, 20, generator=g) < 0.6).float()
    basis = torch.linalg.qr(torch.randn(5, 2, generator=g))[0].T.contiguous()
    A = mr.Sense(maps, mask=mask, basis=basis if rank else None)
    try:
        b = A.H(A(cplx(*A.ishape, seed=5)))
        A.N(b)
    except mr.MissingKernel:
        pytest.skip("kernels for these maps are not shipped (MRLANG_JIT=1)")
    run = {
        "cg": lambda: mr.cg(A.N, b, iters=60),
        "fista": lambda: mr.fista(A.N, b, P.L2(0.1), step=0.05, iters=8),
        "admm": lambda: mr.admm(A.N, b, [P.L2(0.1)], rho=1.0, iters=5, cg_iters=40),
    }[solver]
    whole, parts = both(run, 3)
    assert rel(A.N(parts), A.N(whole)) < 1e-3
    assert solver != "fista" or rel(parts, whole) < 1e-5


def test_the_step_is_that_of_the_whole_volume(both):
    E, b, flat, _ = _problem()
    _close(*both(lambda: mr.fista(E.N, b, P.L1(0.05), iters=150), 3), 1e-4)


@pytest.mark.parametrize("rank, axis", [(0, 0), (3, 2)])
def test_conjugate_gradients_come_at_least_as_close(both, rank, axis):
    E, b, *_ = _problem(rank, axis)
    system = E.N + 0.1 * mr.Identity(E.ishape)
    exact = mr.cg(system, b, iters=300, tol=0)

    def far(x):
        d = x - exact
        return float(torch.linalg.vecdot(d.flatten(), system(d).flatten()).real)

    whole, parts = both(lambda: mr.cg(E.N, b, lam=0.1, iters=6, tol=0), 4)
    assert far(parts) <= far(whole) * (1 + 1e-3)
    whole, parts = both(lambda: mr.cg(E.N, b, lam=0.1, iters=300, tol=1e-3), 4)
    for x in (whole, parts):
        assert (system(x) - b).norm() <= 1.01e-3 * b.norm()


@pytest.mark.parametrize("rank, axis", [(0, 0), (0, 2), (3, 1)])
@pytest.mark.parametrize("prior", [P.TotalVariation, P.TotalGeneralizedVariation])
def test_admm(both, rank, axis, prior):
    E, b, flat, _ = _problem(rank, axis)

    def run():
        with torch.no_grad():
            g = [prior(flat, 0.05), P.Wavelet(flat, 0.02)]
            return mr.admm(E.N, b, g, iters=8, cg_iters=30, cg_tol=1e-7, rho=0.5)

    _close(*both(run, 4), 1e-4)


def test_what_looks_along_the_readout_stays_whole(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "4")
    E, b, flat, _ = _problem()
    cpu = b.device

    def parts(prior, normal=E.N):
        return _places.plan(normal, [prior], b, cpu, 50, 4)

    assert parts(P.TotalVariation(flat, 0.1)) is not None
    assert parts(P.TotalVariation((0, 1, 2), 0.1)) is None
    assert parts(P.Wavelet((0, 1, 2), 0.1)) is None
    assert parts(P.L1(0.1, joint_axes=(0,))) is None
    assert parts(lambda v, t: v) is None
    assert _places.plan(E.N, [P.L1(0.1)], b, cpu, 2, 4) is None  # not worth it


def test_a_gradient_through_the_parts(both):
    E, b, *_ = _problem()

    def run():
        y = b.clone().requires_grad_()
        x = mr.cg(E.N, y, lam=0.5, iters=100, tol=1e-6)
        x.abs().square().sum().backward()
        return y.grad

    _close(*both(run, 4), 1e-4)


@pytest.mark.parametrize("rank", [0, 3])
def test_a_mask_alike_along_the_readout_is_not_written_out(monkeypatch, rank):
    E, b, *_ = _problem(rank)
    g = torch.Generator().manual_seed(5)
    maps = torch.randn(3, *b.shape[-3:], dtype=torch.complex64, generator=g)
    mask = (torch.rand(*((5,) if rank else ()), 1, 16, 20, generator=g) < 0.5).float()
    basis = torch.linalg.qr(torch.randn(5, 3, generator=g))[0].T if rank else None

    def encoding(full):
        given = mask.expand(*mask.shape[:-3], *b.shape[-3:]).contiguous()
        return mr.Sense(maps, mask=given if full else mask, basis=basis)

    shapes, whole = [], _linop.Spread.whole

    def seen(self):
        shapes.append(self.shape)
        return whole(self)

    monkeypatch.setattr(_linop.Spread, "whole", seen)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    E = encoding(False)
    x = mr.cg(E.N, b, lam=0.1, iters=9)
    assert not shapes
    _close(mr.cg(encoding(True).N, b, lam=0.1, iters=9), x, 1e-6)
    assert not shapes
    # The kernels of a product on its own read all of it, written out once.
    y = E.N(b)
    assert len(shapes) == 1
    _close(encoding(True).N(b), y, 1e-6)
    assert E.N(b).equal(y) and len(shapes) == 1
    _close(copy.deepcopy(E)(b), encoding(True)(b), 1e-6)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("wide", [False, True])
def test_maps_kept_as_kernels(monkeypatch, axis, rank, wide):
    """Those of the places at hand are made from the kernels."""
    E, b, *_ = _problem(rank, axis)
    shape, g = b.shape[-3:], torch.Generator().manual_seed(7)
    kernels = torch.randn(3, 5, 6, 7, dtype=torch.complex64, generator=g)
    scale = torch.rand(shape, generator=g) if wide else None
    over = 2.0 if wide else 1.0
    C = mr.CoilKernels(kernels, shape, oversampling=over, scale=scale)
    full = _coils.kernels_to_maps(kernels, shape, None, over, scale)
    given = {"image_shape": b.shape}
    given["mask"] = _linop.as_given(E._factors()[0])[(0,) * (not rank)]
    if rank:
        given["basis"] = torch.linalg.qr(torch.randn(5, 3, generator=g))[0].T
        given["mask"] = _linop.as_given(E._factors()[0])
    monkeypatch.setenv("MRLANG_PLACES", "4")
    # The whole bank never exists, but where it is as small as what a core keeps.
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)
    monkeypatch.setattr(_coils._Bank, "make", None)
    x = mr.cg(mr.Sense(C, **given).N, b, lam=0.1, iters=8)
    _close(mr.cg(mr.Sense(full, **given).N, b, lam=0.1, iters=8), x, 2e-6)


@pytest.mark.parametrize("kernels", [False, 6])
def test_a_stack_of_stars(both, kernels):
    """The same spokes at every kz: every slice is a problem of its own."""
    g = torch.Generator().manual_seed(9)
    turn = torch.arange(15) * 2.4
    r = torch.linspace(-10, 9, 40)
    plane = r[None, :, None] * torch.stack([turn.cos(), turn.sin()], -1)[:, None]
    kz = (torch.arange(11.0) - 5).repeat_interleave(15)
    traj = torch.cat([plane.repeat(11, 1, 1), kz[:, None, None].expand(-1, 40, 1)], -1)
    maps = torch.randn(3, 11, 20, 20, dtype=torch.complex64, generator=g)
    E = mr.Sense(maps, traj=traj, kernels=kernels)
    b = torch.randn(E.ishape, dtype=torch.complex64, generator=g)

    def run():
        return mr.fista(E.N, b, P.Wavelet((1, 2), 0.05), step=0.02, iters=7)

    _close(*both(run, 4), 2e-6)


def _turning_stack(frames, slices, n, spokes):
    """Golden-angle spokes that go on turning from frame to frame, the same at
    every kz."""
    r = torch.linspace(-n / 2, n / 2 - 1, 2 * n)
    kz = (torch.arange(float(slices)) - slices // 2).repeat_interleave(spokes)
    made = []
    for f in range(frames):
        turn = (torch.arange(spokes) + f * spokes) * 2.4
        plane = r[None, :, None] * torch.stack([turn.cos(), turn.sin()], -1)[:, None]
        z = kz[:, None, None].expand(-1, 2 * n, 1)
        made.append(torch.cat([plane.repeat(slices, 1, 1), z], -1))
    return torch.stack(made)


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("real", [True, False])
def test_a_stack_with_a_basis_takes_one_function_for_all_slices(both, storage, real):
    g = torch.Generator().manual_seed(9)
    traj = _turning_stack(6, 11, 20, 15)
    basis = torch.randn(6, 3, dtype=None if real else torch.complex64, generator=g)
    basis = torch.linalg.qr(basis)[0].T
    maps = torch.randn(3, 11, 20, 20, dtype=torch.complex64, generator=g)
    given = {"traj": traj, "basis": basis, "storage": storage, "tolerance": 1e-6}
    given["weights"] = torch.linspace(-1, 1, 40).abs() + 0.1
    E = mr.Sense(maps, **given)
    b = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    if "a stack" not in E.N.plan():
        pytest.skip("not built")
    _close(mr.Sense(maps, stack=False, **given).N(b), E.N(b), 1e-3)

    def run():
        g = P.Wavelet((-2, -1), 0.05, joint_axes=(0,))
        return mr.fista(E.N, b, g, step=0.02, iters=7)

    _close(*both(run, 4), 2e-6)
    # One spoke that is somewhere else in one slice, and it is a volume again.
    given["traj"] = traj.clone()
    given["traj"][2, 20, :, 0] += 0.3
    assert "a stack" not in mr.Sense(maps, **given).N.plan()


KINDS = ["readout z", "readout x", "half", "kernels", "stack", "phase"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tol", [0.0, 1e-5])
def test_admm_solves_apart_beside_a_prior_that_looks_along_the_readout(both, kind, tol):
    """The priors see the whole image, the linear solves a few places of it
    (runtime/parts.h): converged ones agree with those of the whole."""
    g = torch.Generator().manual_seed(4)
    shape = (14, 20, 18)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(20, 18, generator=g) < 0.5).float()[None]
    if kind == "readout x":
        mask = (torch.rand(14, 20, generator=g) < 0.5).float()[..., None]
    if kind == "kernels":
        small = torch.randn(4, 5, 5, 5, dtype=torch.complex64, generator=g)
        E = mr.Sense(small, shape, mask=mask, kernels=True)
    elif kind == "stack":
        traj = _turning_stack(6, 11, 20, 15)
        basis = torch.linalg.qr(torch.randn(6, 3, generator=g))[0].T
        maps = torch.randn(3, 11, 20, 20, dtype=torch.complex64, generator=g)
        E = mr.Sense(maps, traj=traj, basis=basis)
    else:
        storage = torch.bfloat16 if kind == "half" else None
        phase = torch.polar(torch.ones(shape), torch.randn(shape, generator=g))
        phase = phase if kind == "phase" else None
        E = mr.Sense(maps, mask=mask, storage=storage, phase=phase)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    size = mr.max_eig(E.N, x)
    b = E.N(x) / size
    seen = []

    def shrunk(v, sigma):
        seen.append(tuple(v.shape))
        return v * 0.8 + 0.1 * v.roll(1, 1 if kind == "readout z" else -1)

    axes = (-3, -2, -1)
    for made in (lambda: P.Wavelet(axes, 0.02), lambda: P.ImplicitPrior(shrunk, 0.1)):

        def run(made=made):
            how = {"rho": 0.3 * size, "iters": 13, "cg_iters": 40, "cg_tol": tol}
            with torch.no_grad():
                return mr.admm(E.N, b * size, made(), **how)

        whole, apart = both(run, 4)
        _close(apart, whole, 2e-4 if tol else 3e-5)
    assert set(seen) == {tuple(b.shape)}


def test_admm_apart_starts_where_it_is_told(both):
    g = torch.Generator().manual_seed(5)
    maps = torch.randn(4, 14, 20, 18, dtype=torch.complex64, generator=g)
    mask = (torch.rand(1, 20, 18, generator=g) < 0.5).float()
    E = mr.Sense(maps, mask=mask)
    b = E.N(torch.randn(E.ishape, dtype=torch.complex64, generator=g))
    x0 = torch.randn(E.ishape, dtype=torch.complex64, generator=g)

    def run():
        prior = [P.Wavelet((-3, -2, -1), 0.5), P.NonNegative()]
        with torch.no_grad():
            return mr.admm(E.N, b, prior, x0=x0, rho=[4, 2, 1], iters=4, cg_iters=60)

    _close(*both(run, 5), 1e-3)


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("pattern", ["random", "regular", "basis"])
def test_a_known_phase_goes_into_the_maps_of_the_places(both, storage, pattern):
    """Real images: partial Fourier's constraint, around the kernel."""
    shape, g = (12, 16, 20), torch.Generator().manual_seed(5)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    mask, basis = (torch.rand(12, 16, 1, generator=g) < 0.6).float(), None
    if pattern == "regular":
        mask = torch.zeros(12, 16, 1)
        mask[::2, 6::2] = 1
    if pattern == "basis":
        mask = (torch.rand(5, 12, 16, 1, generator=g) < 0.6).float()
        basis = torch.linalg.qr(torch.randn(5, 3, generator=g))[0].T.contiguous()
    phase = torch.polar(torch.ones(shape), torch.randn(shape, generator=g))
    E = mr.Sense(maps, mask=mask, basis=basis, phase=phase, storage=storage)
    b = E.H(E(torch.randn(E.ishape, generator=g) + 0j))
    limit = 2e-6 if storage is None else 5e-3  # maps rounded once more
    lead = len(E.ishape) - 3

    def run():
        prior = P.Wavelet((lead, lead + 1), 0.05, joint_axes=(0,) * lead, seed=4)
        return mr.fista(E.N, b, prior, step=0.02, iters=6)

    whole, parts = both(run, 5)
    _close(whole, parts, limit)
    assert not parts.imag.any()


@pytest.mark.parametrize("kind", ["plain", "half", "phase", "tv in plane"])
@pytest.mark.parametrize("tol", [0.0, 1e-6])
def test_an_unrolled_step_has_its_solve_taken_apart(both, kind, tol):
    """Forward, and backward with one more solve of the same kind; the network
    sees the whole image, whose readout it couples."""
    g = torch.Generator().manual_seed(6)
    shape = (14, 20, 18)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(1, 20, 18, generator=g) < 0.5).float()
    phase = torch.polar(torch.ones(shape), torch.randn(shape, generator=g))
    how = {"half": {"storage": torch.bfloat16}, "phase": {"phase": phase}}
    E = mr.Sense(maps, mask=mask, **how.get(kind, {}))
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    size = mr.max_eig(E.N, x)
    b, w = E.N(x) / size, torch.randn(E.ishape, dtype=torch.complex64, generator=g)

    def run():
        gain = torch.tensor(0.7, requires_grad=True)
        given = (b * size).requires_grad_()

        def net(v, sigma):
            return gain * v + 0.1 * v.roll(1, 0)

        prior = [P.ImplicitPrior(net, 0.1)]
        if kind == "tv in plane":
            prior.append(P.TotalVariation((1, 2), 0.05))
        block = mr.ADMMBlock(prior, rho=0.3 * size, cg_iters=50, cg_tol=tol)
        block.rho.requires_grad_()
        out = mr.Unrolled(block, 3)(E.N, given)
        (out.conj() * w).sum().real.backward()
        learned = torch.stack([block.rho.grad * size, gain.grad])
        return out.detach(), given.grad * size, learned

    whole, apart = both(run, 4)
    for one, other in zip(whole, apart, strict=True):
        _close(one, other, 2e-4)


@pytest.mark.parametrize("terms", ["network", "tv", "both"])
def test_a_solve_in_a_step_has_its_own_order_of_the_axes(monkeypatch, terms):
    """All places at once, where a term of the solve couples them."""
    g = torch.Generator().manual_seed(7)
    maps = torch.randn(4, 24, 20, 18, dtype=torch.complex64, generator=g)
    mask = (torch.rand(1, 20, 18, generator=g) < 0.5).float()
    E = mr.Sense(maps, mask=mask)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    size, w = mr.max_eig(E.N, x), torch.randn(E.ishape, generator=g)
    b = E.N(x) / size
    seen, turned = [], _places.Turned

    def noted(*args):
        seen.append(turned(*args))
        return seen[-1]

    def run():
        priors = [P.ImplicitPrior(lambda v, sigma: 0.7 * v, 0.1)] * (terms != "tv")
        if terms != "network":
            priors.append(P.TotalVariation((0, 2), 0.05))
        block = mr.ADMMBlock(priors, rho=0.3 * size, cg_iters=50, cg_tol=0.0)
        given = (b * size).requires_grad_()
        out = mr.Unrolled(block, 3)(E.N, given)
        (out * w).sum().real.backward()
        return out.detach(), given.grad * size

    monkeypatch.setattr(_places, "Turned", noted)
    monkeypatch.setattr(_layout, "ORDERED", True)
    monkeypatch.setenv("MRLANG_PLACES", "0")
    whole = run()
    assert not seen
    monkeypatch.setenv("MRLANG_PLACES", "")
    other = run()
    assert seen and bool(seen[0].terms) == (terms != "network")
    for one, two in zip(whole, other, strict=True):
        _close(one, two, 2e-4)


@pytest.mark.parametrize("slab", [None, 2])
@pytest.mark.parametrize("frames", [(), (6,)])
@pytest.mark.parametrize("along", [-3, -2, -1])
def test_a_large_mask_is_written_out_for_a_while(monkeypatch, along, frames, slab):
    """The same products and gradients, and nothing of it stays with the operator."""
    size, shape = (8, 10, 12), [*frames, 8, 10, 12]
    shape[along] = 1
    g = torch.Generator().manual_seed(1)
    mask = (torch.rand(shape, generator=g) < 0.5).float()
    maps, x = cplx(3, *size, seed=2), cplx(*frames, *size, seed=3)

    def made(mask):
        C = mr.Coils(maps, x.shape)
        F = mr.FFT(C.oshape, axes=(-3, -2, -1))
        return mr.Sampling(mask, C.oshape) @ F @ C

    whole = made(mask.expand(*frames, *size).contiguous())
    monkeypatch.setattr(_linop.Spread, "LEAST", 1)
    A = made(mask)
    b = whole(x)
    with mr.memory(slab=slab):
        assert rel(A(x), b) < 1e-6
        assert rel(A.H(b), whole.H(b)) < 1e-6
        assert rel(A.N(x), whole.N(x)) < 1e-6
        assert rel(mr.cg(A.N, x, iters=4), mr.cg(whole.N, x, iters=4)) < 1e-5
        grads = []
        for op in (A, whole):
            v = x.clone().requires_grad_()
            op(v).abs().pow(2).mul(0.5).sum().backward()
            grads.append(v.grad)
        assert rel(*grads) < 1e-6
    del b, v, grads, op, whole
    gc.collect()
    held = [m for m in gc.get_objects() if type(m) is torch.Tensor]
    full = (*frames, *size)
    ours = [m for m in held if m.shape == full and m.dtype == torch.float32]
    assert not ours


@pytest.mark.parametrize("size", [3, 16])
def test_maps_in_host_memory_cross_ahead(size):
    """The next places are gathered while those at hand are worked on."""
    maps = cplx(3, 16, 8, 12, seed=1).permute(0, 3, 1, 2)  # the readout last in memory
    size = min(size, 12)
    room = torch.empty(3, size, 16, 8, dtype=maps.dtype)
    crossing = _layout._Crossing(maps, room)
    last = 12 - size
    for at in [0, 3, 6, last, 0, 3, 9, 1] if last else [0, 0]:  # and out of turn
        crossing.fill(room, at)
        assert torch.equal(room, maps[:, at : at + size])


@pytest.mark.parametrize("stays", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
def test_the_plan_of_a_solve_serves_the_next(monkeypatch, rank, stays):
    """The operator of a few places waits for the next solve, without its maps unless
    they are small: then it is made once."""
    monkeypatch.setattr(_layout, "SMALL", 1 << 20 if stays else 0)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    E, b, *_ = _problem(rank)
    made, around = [], _layout.Flat.around

    def seen(self, maps, between):
        made.append((maps, around(self, maps, between)))
        return made[-1][1]

    monkeypatch.setattr(_layout.Flat, "around", seen)
    want = mr.cg(E.N, b, iters=4)
    for size in (1000, 0):  # what is allocated in between moves the maps, or not
        gc.collect()
        assert bool(made[-1][0].untyped_storage().nbytes()) == stays
        other = torch.empty(size)
        assert torch.equal(mr.cg(E.N, b, iters=4), want)
        del other
    assert not stays or len(made) == 1
    # Two at once have maps of their own.
    flat = _layout._flat(E.N)
    first, second = (_places.Places(flat, [], b, "cpu", 4) for _ in range(2))
    assert first.maps.data_ptr() != second.maps.data_ptr()
    assert first.normal is not second.normal


def test_a_pattern_written_into_is_read_again(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "4")
    maps = torch.randn(3, 11, 16, 20, dtype=torch.complex64)
    mask = (torch.rand(1, 16, 20) < 0.6).float()
    b = torch.randn(11, 16, 20, dtype=torch.complex64)
    E = mr.Sense(maps, mask=mask)
    mr.cg(E.N, b, iters=3)
    (w,) = (_linop.as_given(f) for f in E._factors() if isinstance(f, mr.Diagonal))
    for axis, step in enumerate(w.stride()):
        w = w if step else w.narrow(axis, 0, 1)
    w.mul_(2)
    flat = _layout._flat(E.N)
    assert float(flat.between.max()) > 1.5


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("every", [0, 2])
@pytest.mark.parametrize("solver", ["cg", "fista", "admm"])
def test_a_weight_of_the_image_goes_into_the_maps_of_a_solve(
    monkeypatch, solver, every, real
):
    """The phase of a diffusion shot, which stands in front of the encoding, hides
    neither the readout nor a regular pattern."""
    g, shape = torch.Generator().manual_seed(3), (12, 16, 20)
    maps, weight = cplx(3, *shape), 1 + 0.3 * cplx(*shape)
    mask = (torch.rand(*shape[:2], 1, generator=g) < 0.6).float()
    if every:
        mask = torch.zeros(shape[1], 1)
        mask[::every] = 1
    phase = torch.polar(torch.ones(shape), torch.rand(shape, generator=g))
    within = {"phase": phase} if real else {}
    first = mr.RealImage(phase) if real else mr.Diagonal(phase, shape)
    behind = mr.Sense(maps, mask=mask) @ mr.Diagonal(weight, shape) @ first
    known = mr.Sense(maps * weight * (1 if real else phase), mask=mask, **within)
    b, made, plan = behind.N(cplx(*shape)), [], _places.plan

    def seen(*args, **how):
        made.append(plan(*args, **how))
        return made[-1]

    def solve(normal):
        if solver == "cg":
            return mr.cg(normal, b, lam=0.5, iters=5)  # rounding grows after
        if solver == "fista":
            return mr.fista(normal, b, P.L1(0.01), iters=10, step=0.02)
        return mr.admm(normal, b, P.TotalVariation((-2, -1), 0.01), iters=4)

    monkeypatch.setattr(_places, "plan", seen)
    monkeypatch.setenv("MRLANG_PLACES", "3")
    want = solve(known.N)  # as many places at a time: ADMM's inner solves are theirs
    assert any(made)
    made.clear()
    got = solve(behind.N)
    assert any(made)
    assert rel(got, want) < 2e-5


@pytest.mark.parametrize("size", [None, 3])
@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("solver", ["cg", "admm"])
def test_shots_with_a_phase_each_are_solved_a_few_places_at_a_time(
    monkeypatch, solver, real, size
):
    """The sum of their normal operators, each with its lines and its phase."""
    g, shape = torch.Generator().manual_seed(4), (12, 16, 20)
    maps = cplx(3, *shape) / 8
    phases = torch.polar(torch.ones(3, *shape), 6 * torch.rand(3, *shape, generator=g))
    masks = (torch.rand(3, *shape[:2], 1, generator=g) < 0.4).float()
    if size:  # the maps are not always the same for all of them
        maps = [maps, maps * 1.5, maps * 0.5]
    else:
        maps = [maps] * 3
    shots = [
        mr.Sense(m, mask=k) @ mr.Diagonal(p, shape)
        for m, k, p in zip(maps, masks, phases, strict=True)
    ]
    A = mr.stack(shots)
    if real:
        A = A @ mr.RealImage(phases[0].conj())
    b, made, plan = A.H(A(cplx(*shape))), [], _places.plan

    def solve():
        if solver == "cg":
            return mr.cg(A.N, b, lam=0.1, iters=60)
        return mr.admm(A.N, b, P.TotalVariation((-3, -2), 0.01), iters=100, rho=0.05)

    def seen(*args, **how):
        made.append(plan(*args, **how))
        return made[-1]

    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = solve()
    monkeypatch.setattr(_places, "plan", seen)
    if size:
        monkeypatch.setenv("MRLANG_PLACES", str(size))
    else:  # by the rule, which on a processor asks for the threads
        monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
        monkeypatch.delenv("MRLANG_PLACES")
    got = solve()
    assert any(type(few) is _items.Items and few.found.summed for few in made)
    assert rel(got, want) < 2e-4


#: ms an iteration of ten of conjugate gradients on an A40 with 8 coils, all places as
#: they lie and a few at a time (bench/around_image.py, 4b28e343).
TIMED = [
    ("plain", (32, 192, 192), 1.79, 3.86),
    ("plain", (96, 128, 128), 2.41, 1.76),
    ("plain", (192, 192, 192), 7.98, 5.62),
    ("plain", (256, 256, 256), 18.20, 12.71),
    ("phase", (32, 192, 192), 1.90, 4.32),
    ("phase", (192, 192, 192), 8.64, 6.73),
    ("phase", (256, 256, 256), 20.13, 15.44),
]


def seconds(op, card, queued=False):
    card = dataclasses.replace(card, launch=0.0) if queued else card
    way = _counts.way(op, "lines")
    return _counts.counted(op).on_card(way, _choices._numbers(card))


def in_parts(flat, size, card):
    """As ``_places._faster`` adds them up."""
    one = flat.around(flat.room(size, "meta"), flat.between)
    parts = -(-flat.image[0] // size)
    return seconds(one, card) + (parts - 1) * seconds(one, card, True)


#: ms an iteration of twenty on an A40, whole and by places, which of the axes is alike,
#: and whether the whole is turned where it lies (pull request 342).
AGAIN = [
    ("cg", (192, 192, 192), 8, 0, 4.04, 4.35),
    ("cg", (320, 320, 320), 6, 0, 20.35, 21.87),
    ("cg", (64, 256, 256), 24, 0, 3.66, 4.09),
    ("cg", (192, 192, 192), 8, 2, 6.00, 4.33),
    ("cg", (256, 256, 256), 8, 2, 13.99, 9.93),
    ("cg", (320, 320, 320), 6, 2, 28.28, 22.19),
    ("cg", (160, 224, 224), 4, 2, 6.54, 4.64),
    ("cg", (64, 256, 256), 24, 2, 6.92, 5.00),
    ("fista", (256, 256, 256), 8, 0, 12.08, 13.28),
    ("fista", (256, 256, 256), 8, 2, 12.54, 13.34),
    ("fista", (240, 256, 320), 12, 2, 22.74, 24.28),
]


@pytest.mark.parametrize("solver, shape, coils, alike, whole, apart", AGAIN)
def test_the_way_a_card_was_faster_by(solver, shape, coils, alike, whole, apart):
    """An image that lies in the order of the passes stays whole, and one that is turned
    into it.  Any other goes by places, which wait for their launches only once."""
    a40 = _choices._reached(_choices._known()["MACHINES"]["NVIDIA A40"], "cuda")
    maps = torch.zeros((), dtype=torch.complex64).expand(coils, *shape)
    some = [1 if a == alike else n for a, n in enumerate(shape)]
    mask = (torch.arange(math.prod(some)) % 7 < 3).float().view(some)
    N = mr.Sense(maps, mask=mask).N
    flat = _layout._flat(N)
    assert flat.order[0] == alike
    solve = True, 1, 20, 4.0, 30 << 30
    _, size = extension().places((flat.said(False),), (), (), solve, -1, -1)
    lines = seconds(_lattice.stand_in(N, torch.device("cuda")), a40)
    how = flat.said(False), solve, lines, in_parts(flat, size, a40), size
    how = *how, 8 * math.prod(maps.shape), 1, a40.memory, solver == "fista"
    assert extension().apart_on_card(*how) == (apart < whole)


def test_what_does_not_fit_on_a_card_goes_by_places():
    """Whatever the products take."""
    said = (0, 1, 2), (256, 256, 256), 8, 1, 0, 0, False, False, False
    how = 1e-2, 3e-2, 32, 0, 1, 5e11, False
    for budget, few in ((2 << 30, False), (512 << 20, True)):
        solve = True, 1, 8, 10.0, budget
        assert extension().apart_on_card(said, solve, *how) == few


@pytest.mark.parametrize("kind, shape, whole, few", TIMED)
def test_a_card_takes_places_apart_where_that_is_faster(kind, shape, whole, few):
    """The rule told by a product's seconds as the planner predicts them, without a
    card: by its own speeds of an A40."""
    a40 = _choices._reached(_choices._known()["MACHINES"]["NVIDIA A40"], "cuda")
    maps = torch.zeros((), dtype=torch.complex64).expand(8, *shape)
    mask = (torch.arange(shape[0] * shape[1]) % 5 < 2).float()
    N = mr.Sense(maps, mask=mask.view(*shape[:2], 1)).N
    flat = _layout._flat(N)
    solve = True, 1, 10, 4.0, 30 << 30
    phased = kind == "phase"
    at, size = extension().places((flat.said(phased),), (), (), solve, -1, -1)
    assert at == 0 and size > 0
    apart = in_parts(flat, size, a40)
    lines = _lattice.stand_in(N, torch.device("cuda"))
    bytes_ = 8 * math.prod(maps.shape)
    found = extension().apart_on_card(
        flat.said(phased),
        solve,
        seconds(lines, a40),
        apart,
        size,
        bytes_,
        1,
        a40.memory,
        False,
    )
    assert found == (few < whole)


def test_a_card_fills_itself_with_places_of_a_sum():
    """Not one place after the other, as there was no end to what they save."""
    said = (2, 0, 1), (192, 192, 192), 32, 1, 0, 0, True, True, False
    solve = True, 1, 10, 4.0, 30 << 30
    assert extension().places((said,), (), (), solve, -1, -1) == (0, 48)


@pytest.mark.parametrize(
    "asked, size, of_a_fit", [(-1, 0, 0), (0, 0, 0), (1, 48, 28), (6, 6, 6)]
)
def test_a_card_keeps_a_regular_pattern_whole_unless_asked(asked, size, of_a_fit):
    """Its short transforms are of whole volumes; and few products are not worth it."""
    said = (2, 0, 1), (192, 192, 192), 32, 1, 0, 0, False, False, True
    solve = True, 1, 10, 4.0, 30 << 30
    assert extension().places((said,), (), (), solve, asked, -1)[1] == size
    assert extension().fits(said, solve, asked, -1) == of_a_fit
    few = True, 1, 3, 4.0, 30 << 30
    assert extension().places((said,), (), (), few, asked, -1)[1] == 0


def test_the_choice_of_a_card_is_made_once_for_an_operator(monkeypatch):
    """With a phase the operator without it is another object in every solve."""
    # Simulate both inputs of the card rule. Host tensors do not
    # identify a CUDA device whose memory rate can be queried.
    card = next(iter(_places._choices._known()["MACHINES"].values()))
    monkeypatch.setattr(_places._choices, "machine", lambda _: card)
    made = []
    monkeypatch.setattr(
        _places._choices, "predicted", lambda op, *_: made.append(op) or 1e-3
    )
    maps = torch.randn(2, 8, 12, 10, dtype=torch.complex64)
    phase = torch.polar(torch.ones(8, 12, 10), torch.rand(8, 12, 10))
    E = mr.Sense(maps, mask=(torch.rand(1, 12, 10) < 0.5).float())
    N = (E @ mr.Diagonal(phase)).N
    for _ in range(3):
        inner, _, weight = _layout.about_image(N)
        assert weight is not None
        solve = True, 1, 10, 4.0, 1 << 30
        how = _layout._flat(inner), solve, 4, True, torch.device("cpu")
        _places._faster(N, *how)
    assert len(made) == 3
    # A retained operator must not reuse prices from another calibration.
    from dataclasses import replace

    card = replace(card, launch=card.launch * 2 + 1e-6)
    _places._faster(N, *how)
    _places._faster(N, *how)
    assert len(made) == 6
