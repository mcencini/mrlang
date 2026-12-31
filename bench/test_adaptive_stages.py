"""Stationarity, derivatives and refusal paths on three adaptive CPU routes."""

import mrlang as mr
import pytest
import torch
from mrlang import _adaptive_stages, _runtime
from torch.autograd import forward_ad

from bench.adaptive_stages import oracle, sparse
from bench.echo_integration import _products
from bench.echo_selection import case

pytestmark = pytest.mark.skipif(
    _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None,
    reason="needs native CPU solvers and lines",
)


@pytest.mark.parametrize("method", ["admm", "fista"])
def test_original_l1_and_derivatives(method):
    w, data, probe = sparse(6)
    op = mr.Mix(w, data.shape)
    data.requires_grad_()

    def solve(x, **kwargs):
        return mr.adaptive_proximal(
            mr.LeastSquares(op, x, 0.5), weight=0.1, method=method, **kwargs
        )

    result = solve(data)
    assert result.stages[0].storage == "bf16" and result.stages[-1].storage == "fp32"
    assert result.residual <= 1e-5
    want = oracle(w, data)
    torch.testing.assert_close(result.x, want.cfloat(), atol=2e-6, rtol=2e-6)
    (got,) = torch.autograd.grad(result.x, data, probe)
    (ref,) = torch.autograd.grad(want, data, probe.cdouble())
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=1e-4)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(data.detach(), probe)
        actual = forward_ad.unpack_dual(solve(dual).x).tangent
        expected = forward_ad.unpack_dual(oracle(w, dual)).tangent
        torch.testing.assert_close(actual, expected.cfloat(), atol=2e-5, rtol=1e-4)
    loose = solve(data.detach(), tol=0.01)
    assert loose.stages[-1].storage == "bf16" and loose.residual <= 0.01
    short = solve(data.detach(), check=3)
    assert len(short.stages) == 1 and "reuse" in short.stages[0].decision
    with pytest.raises(ArithmeticError, match="proximal residual"):
        solve(data.detach(), iters=1, tol=1e-7)


def test_refuse_nonsmooth_or_unsupported():
    a = torch.eye(2)[:, :, None].expand(-1, -1, 4).contiguous()
    y = torch.full((2, 4), 0.125, dtype=torch.complex64, requires_grad=True)

    def solve(w):
        p = mr.LeastSquares(mr.Mix(w, y.shape), y, 0.5)
        return mr.adaptive_proximal(p, method="fista", weight=0.125)

    with pytest.raises(ArithmeticError, match="active set"):
        solve(a)
    with pytest.raises(ValueError, match="fixed"):
        solve(a.requires_grad_())


def test_stalled_proposal_is_discarded(monkeypatch):
    w, y, _ = sparse(6)
    p = mr.LeastSquares(mr.Mix(w, y.shape), y, 0.5)
    original = mr.fista

    def stalled(normal, rhs, prior, **kw):
        if kw["iters"] == 10:
            return kw["x0"]
        return original(normal, rhs, prior, **kw)

    monkeypatch.setattr(_adaptive_stages, "fista", stalled)
    fit = mr.adaptive_proximal(p, method="fista", weight=0.1)
    assert fit.stages[0].decision == "no progress"
    torch.testing.assert_close(fit.x, oracle(w, y).cfloat(), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("weak", [False, True])
def test_echo_products(weak):
    p, t, lam, sample = case(8, weak)
    y = sample(0)
    ref = _products("reference", p, y, t, lam)
    t.requires_grad_()
    lam.requires_grad_()
    model = mr.LookLocker(t, p.shape[1:])
    fit = mr.adaptive_echo_fit(model, y, p, lam=lam)
    assert fit.residual <= 1e-6
    assert (fit.stages[0].storage == "bf16") == (not weak)
    assert fit.stages[-1].storage == "fp32"
    (g,) = torch.autograd.grad(fit.x[0].real.mean(), lam, create_graph=True)
    (mixed,) = torch.autograd.grad(g, t)
    for got, want in zip((fit.x, g, mixed), ref, strict=True):
        assert (got - want).norm() <= 5e-4 * want.norm()
    with pytest.raises(ArithmeticError, match="original echo gradient"):
        mr.adaptive_echo_fit(model, y, p, lam=lam, iters=1)


def test_rejected_compact_echo_retries_same_problem(monkeypatch):
    prior, t, lam, sample = case(8)
    data = sample(0)
    model = mr.LookLocker(t, prior.shape[1:])
    full = mr.adaptive_echo_fit(model, data, prior, lam=lam, precision="full")
    assert all(s.storage == "fp32" for s in full.stages)
    cg = mr.cg
    calls = 0

    def first_bad(normal, rhs, **settings):
        nonlocal calls
        calls += 1
        if calls == 1:
            return torch.zeros_like(rhs)
        return cg(normal, rhs, **settings)

    monkeypatch.setattr(_adaptive_stages, "cg", first_bad)
    auto = mr.adaptive_echo_fit(model, data, prior, lam=lam)
    assert auto.stages[0].decision == "failed original step check"
    assert all(s.storage == "fp32" for s in auto.stages[1:])
    torch.testing.assert_close(auto.x, full.x)
