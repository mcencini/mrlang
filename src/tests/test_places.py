"""A solve for a few places along the readout after the other
(mrlang/_places.py): the answer of the whole volume at once."""

import mrlang as mr
import pytest
import torch
from mrlang import _places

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

        def seen(*args):
            made.append(plan(*args))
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
