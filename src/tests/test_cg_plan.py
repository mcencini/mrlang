"""One-shot CPU preconditioner plans, without changing cg's explicit API."""

import mrlang as mr
import pytest
import torch
from mrlang import _precond
from test_precond import disc, smooth_maps, spokes


def direct():
    return mr.NUFFT(spokes(64, 24), (64, 64), toeplitz=False)


@pytest.mark.parametrize("coils", [False, True])
def test_direct_shifted_plan_solves_the_original_system(coils):
    encoding = direct()
    if coils:
        encoding = mr.Sense(smooth_maps(6, 64, 64), traj=spokes(64, 24), toeplitz=False)
    b = encoding.H(encoding(disc(64)))
    top = float(mr.max_eig(encoding.N, b))
    settings = dict(lam=top * 1e-3, iters=300)
    plan = _precond.cg_plan(encoding, b, precond="auto", top=top, **settings)
    assert plan.normal is encoding.N
    assert plan.eligible and isinstance(plan.precond, mr.Circulant)
    x = mr.cg(plan.normal, b, precond=plan.precond, tol=1e-5, **settings)
    residual = encoding.H(encoding(x)) + settings["lam"] * x - b
    assert residual.norm() <= 1e-5 * b.norm()


def test_explicit_and_default_choices_do_not_attempt_setup(monkeypatch):
    a, b = direct(), disc(64)

    def forbidden(*args):
        pytest.fail("unexpected setup")

    monkeypatch.setattr(_precond, "chosen", forbidden)
    settings = dict(lam=1e-3, iters=300, top=1)
    assert _precond.cg_plan(a, b, **settings).precond is None
    for explicit in (None, mr.Diagonal(torch.ones_like(b), b.shape), mr.Circulant(a)):
        plan = _precond.cg_plan(a, b, precond=explicit, **settings)
        assert not plan.eligible and plan.precond is explicit
        assert plan.reason == "caller choice"
    with pytest.raises(ValueError):
        _precond.cg_plan(a, b, precond="automatic", **settings)


def test_decline_before_setup(monkeypatch):
    a, b = direct(), disc(64)

    def decline(encoding=a, rhs=b, **changes):
        settings = dict(lam=1e-3, iters=300, top=1, precond="auto")
        plan = _precond.cg_plan(encoding, rhs, **(settings | changes))
        assert not plan.eligible and plan.precond is None
        return plan.reason

    def forbidden(*args):
        pytest.fail("unexpected setup")

    monkeypatch.setattr(_precond, "chosen", forbidden)
    for value in (0, -1, 1e-40, 1e40, float("nan"), float("inf"), torch.tensor(1.0)):
        assert "shift" in decline(lam=value)
        assert "scale" in decline(top=value)
    assert "scale" in decline(top=None)
    assert "short" in decline(iters=1)
    assert "spread" in decline(lam=0.01)
    assert "image" in decline(rhs=b.real)
    assert "image" in decline(rhs=b[None])
    assert "fixed" in decline(rhs=b.clone().requires_grad_())
    assert "nonzero" in decline(rhs=b * 0)
    assert "direct" in decline(a.N)
    assert "fixed" in decline(
        mr.NUFFT(spokes(64, 24).requires_grad_(), b.shape, toeplitz=False)
    )
    maps = smooth_maps(6, 64, 64)
    assert "direct" in decline(
        mr.Sense(maps, traj=spokes(64, 24), toeplitz=False, storage=torch.bfloat16)
    )
    assert "direct" in decline(mr.NUFFT(spokes(64, 24), b.shape, toeplitz=True))
    assert "direct" in decline(mr.Diagonal(-torch.ones_like(b), b.shape))
    other = direct()
    other._kept["N"] = a.N  # same shapes and paired, but belongs to another encoding
    assert "direct" in decline(other)


def test_budget_and_unsafe_reciprocal(monkeypatch):
    a, b = direct(), disc(64)

    def plan():
        return _precond.cg_plan(a, b, precond="auto", lam=0.001, top=1, iters=300)

    with monkeypatch.context() as patch:
        patch.setattr(_precond._stream, "budget", lambda _: 0)
        assert "memory" in plan().reason
    made = plan().precond
    monkeypatch.setattr(_precond, "chosen", lambda *args: made)
    for value in (float("nan"), 1e-36, 1e38):
        made.spectrum.fill_(value)
        made.largest = value
        assert "inverse range" in plan().reason


def cartesian(spread=20, n=64):
    generator = torch.Generator().manual_seed(259)
    mask = torch.rand(n, n, generator=generator) > 0.3
    maps = smooth_maps(6, n, n) * torch.linspace(1 / spread, 1, n)
    return (
        mr.Sampling(mask, maps.shape)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps, (n, n))
    )


def test_cartesian_jacobi_plan_and_locks():
    a = cartesian()
    b = a.H(a(disc(64)))
    settings = dict(lam=0.003, iters=300)
    plan = mr.cg_plan(a, b, precond="auto", **settings)
    assert plan.eligible and isinstance(plan.precond, mr.Diagonal)
    assert plan.normal is a.N and "Jacobi" in plan.reason
    assert plan.precond.weights.nbytes == b.nbytes // 2
    x = mr.cg(plan.normal, b, precond=plan.precond, tol=3e-6, **settings)
    residual = a.H(a(x)) + settings["lam"] * x - b
    assert residual.norm() <= 3e-6 * b.norm()
    assert mr.cg_plan(a, b, **settings).precond is None
    for explicit in (None, mr.Identity(b.shape)):
        pinned = mr.cg_plan(a, b, precond=explicit, **settings)
        assert not pinned.eligible and pinned.precond is explicit


@pytest.mark.parametrize("centered", [False, True])
def test_weighted_cartesian_jacobi_diagonal(centered):
    g = torch.Generator().manual_seed(290)
    maps = smooth_maps(3, 64, 64) * torch.linspace(0, 1, 64)
    w = torch.randn(maps.shape, generator=g, dtype=torch.float32)
    fft = mr.FFT(maps.shape, (1, 2), centred=centered)
    a = mr.Diagonal(w) @ fft @ mr.Coils(maps, (64, 64))
    lam = 0.003
    plan = mr.cg_plan(a, disc(64), precond="auto", lam=lam, iters=60)
    assert plan.eligible
    for i, j in [(0, 0), (12, 31), (63, 54)]:
        unit = torch.zeros(a.ishape, dtype=torch.complex64)
        unit[i, j] = 1
        exact = 1 / (a(unit).cdouble().norm().square() + lam)
        torch.testing.assert_close(
            plan.precond.weights[i, j].double(), exact, atol=1e-6, rtol=2e-6
        )


def test_cartesian_jacobi_declines(monkeypatch):
    a = cartesian()
    mask, _, coils = a._factors()

    def decline(op=a, rhs=None, iters=50, lam=0.003):
        rhs = disc(64) if rhs is None else rhs
        plan = mr.cg_plan(op, rhs, precond="auto", lam=lam, iters=iters)
        assert not plan.eligible and plan.precond is None
        return plan.reason

    assert "spread" in decline(cartesian(1))
    assert "spread" in decline(lam=1.0)
    assert "short" in decline(iters=1)
    assert "small" in decline(cartesian(n=32), disc(32))
    assert "nonzero" in decline(rhs=disc(64) * 0)
    assert "fixed" in decline(rhs=disc(64).requires_grad_())
    assert "axes" in decline(mask @ mr.FFT(coils.oshape, 1) @ coils)
    other = cartesian()
    other._kept["N"] = a.N
    assert "paired" in decline(other)
    with monkeypatch.context() as patch:
        patch.setattr(_precond._stream, "budget", lambda _: 0)
        assert "memory" in decline()
    coils.weights[0, 0, 0] = float("nan")
    assert "unsafe" in decline()
