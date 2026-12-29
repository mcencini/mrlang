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
