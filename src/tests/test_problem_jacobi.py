"""Automatic CPU Jacobi selection, original equations and method locks."""

import mrlang as mr
import pytest
import torch
from mrlang import _least_squares, _precond
from mrlang._linop import as_given
from test_cg_plan import cartesian
from test_precond import disc


def problem(spread=20):
    a = cartesian(spread)
    return mr.LeastSquares(a, a(disc(64)), 0.003**0.5)


def independent(task, x):
    mask, fft, coils = task.encoding._factors()
    w = as_given(mask).cdouble()
    c = as_given(coils).cdouble()
    axes = (-2, -1)

    def transform(y, inverse):
        fn = torch.fft.ifftn if inverse else torch.fft.fftn
        if fft.centered:
            y = torch.fft.ifftshift(y, dim=axes)
        z = fn(y, dim=axes, norm="ortho")
        return torch.fft.fftshift(z, dim=axes) if fft.centered else z

    def ah(y):
        return (c.conj() * transform(w.conj() * y, True)).sum(0)

    x = x.cdouble()
    b = task.data.cdouble()
    r = w * transform(c * x, False) - b
    return (ah(r) + task.damp**2 * x).norm() / ah(b).norm()


@pytest.mark.parametrize("weighted", [False, True])
def test_original_equation_and_reduction(weighted):
    task = problem()
    if weighted:
        mask, fft, coils = task.encoding._factors()
        w = as_given(mask).expand(mask.oshape) * torch.linspace(0.7, 1.0, 64)
        a = mr.Diagonal(w) @ fft @ coils
        task = mr.LeastSquares(a, a(disc(64)), task.damp)
    plain = mr.solve(task)
    fit = mr.solve(task, precond="auto")
    assert plain.result.method == fit.result.method == "cg"
    assert fit.result.iterations < plain.result.iterations
    assert "Jacobi" in fit.result.reason and not fit.refusals
    assert fit.result.forward_calls == fit.result.iterations + 1
    assert fit.result.adjoint_calls == fit.result.iterations + 2
    assert independent(task, fit.x) < 1e-5
    assert fit.result.normal_residual <= 1e-5 * fit.result.initial_normal_residual


def test_budget_and_pins(monkeypatch):
    task = problem()
    options = dict(precond="auto", method="cg")
    cap = mr.solve(task, **options).peak_planned_bytes
    fit = mr.solve(task, memory=cap, **options)
    assert "Jacobi" in fit.result.reason

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected setup")

    monkeypatch.setattr(_precond, "cg_plan", forbidden)
    with mr.memory(budget=cap - 1):
        low = mr.solve(task, memory=2 * cap, **options)
    assert "Jacobi" in low.refusals[0] and low.peak_planned_bytes < cap
    assert (
        low.result.method == "cg"
        and low.result.adjoint_calls == low.result.iterations + 2
    )
    assert mr.solve(task, **options, optimize="memory").result.method == "cg"
    assert not mr.solve(task, method="cg", precond=None).refusals
    with pytest.raises(MemoryError):
        mr.solve(task, memory=low.peak_planned_bytes - 1, **options)
    for pin in (
        dict(method="direct"),
        dict(precision="double"),
        dict(implicit=True),
    ):
        with pytest.raises(ValueError, match="preconditioning"):
            mr.solve(task, precond="auto", **pin)
    for invalid in ("automatic", False, mr.Identity(task.encoding.ishape)):
        with pytest.raises(ValueError, match="precond"):
            mr.solve(task, precond=invalid)


def test_decline_and_recompute():
    task = problem(1)
    out = mr.solve(task, precond="auto")
    assert out.result.method == "cg" and "spread" in out.refusals[0]
    assert out.result.adjoint_calls == out.result.iterations + 3
    assert out.peak_planned_bytes >= out.result.state_bytes
    task.encoding._factors()[-1].weights.mul_(torch.linspace(0.05, 1, 64))
    new = mr.solve(task, precond="auto")
    assert "Jacobi" in new.result.reason and independent(task, new.x) <= 1e-5


def test_residual_failure_raises(monkeypatch):
    task = problem()
    calls = []

    def corrupt(a, rhs, lam, tol, iters, check):
        calls.append((lam, iters, check))
        return torch.zeros_like(rhs), 1

    monkeypatch.setattr(_least_squares, "_cg", corrupt)
    with pytest.raises(FloatingPointError, match="Jacobi CG failed original normal"):
        mr.solve(task, precond="auto", iters=44, check=3)
    assert calls == [(0, 44, 3)]


def test_zero_and_direct():
    task = problem()
    task.data.zero_()
    out = mr.solve(task, precond="auto")
    assert "nonzero" in out.refusals[0] and out.result.iterations == 0
    a = mr.Diagonal(torch.ones(64, 64))
    out = mr.solve(mr.LeastSquares(a, disc(64), 1), precond="auto")
    assert out.result.method == "direct" and not out.refusals


def test_unpaired_normal_refused():
    task = problem()
    task.encoding._kept["N"] = cartesian(2).N
    out = mr.solve(task, precond="auto")
    assert out.result.method == "cg" and "paired" in out.refusals[0]
    assert independent(task, out.x) < 1e-5


def test_complex_weight_guard():
    task = problem()
    mask, fft, coils = task.encoding._factors()
    w = as_given(mask).expand(mask.oshape) * (0.8 + 0.3j)
    a = mr.Diagonal(w) @ fft @ coils
    task = mr.LeastSquares(a, a(disc(64)), task.damp)
    # A rewritten normal can lose explicit pairs. Respect cg_plan either way.
    plan = _precond.cg_plan(
        a, a.H(task.data), lam=task.damp**2, iters=100, precond="auto"
    )
    fit = mr.solve(task, precond="auto")
    assert ("Jacobi" in fit.result.reason) == plan.eligible
    if not plan.eligible:
        assert plan.reason in fit.refusals[0]
    assert independent(task, fit.x) < 1e-5


@pytest.mark.parametrize("method", ["lsmr", "lsqr"])
@pytest.mark.parametrize("weighted", [False, True])
def test_bidiagonal_original_equation(method, weighted):
    task = problem()
    if weighted:
        mask, fft, coils = task.encoding._factors()
        weights = as_given(mask).expand(mask.oshape) * torch.linspace(0.7, 1, 64)
        a = mr.Diagonal(weights) @ fft @ coils
        task = mr.LeastSquares(a, a(disc(64)), task.damp)
    plain = mr.solve(task, method=method, iters=150)
    fit = mr.solve(task, method=method, precond="auto", iters=150)
    assert fit.result.method == method
    assert "Jacobi" in fit.result.reason and not fit.refusals
    assert fit.result.iterations < plain.result.iterations
    assert fit.result.adjoint_calls == fit.result.forward_calls + 2
    assert fit.result.forward_calls > fit.result.iterations
    assert independent(task, fit.x) <= 1e-5
    assert fit.result.normal_residual <= 1e-5 * fit.result.initial_normal_residual
    torch.testing.assert_close(
        fit.result.residual, float((task.encoding(fit.x) - task.data).cdouble().norm())
    )


@pytest.mark.parametrize("method", ["lsqr", "lsmr", "cg"])
def test_required_jacobi_and_budget(method):
    task = problem()
    fit = mr.solve(task, method=method, precond="jacobi")
    cap = fit.peak_planned_bytes
    locked = mr.solve(task, method=method, precond="jacobi", memory=cap)
    torch.testing.assert_close(locked.x, fit.x)
    with pytest.raises(MemoryError, match="Jacobi needs"):
        mr.solve(task, method=method, precond="jacobi", memory=cap - 1)
    fallback = mr.solve(task, method=method, precond="auto", memory=cap - 1)
    assert fallback.result.method == method and fallback.peak_planned_bytes < cap
    assert "Jacobi needs" in fallback.refusals[0]
    with pytest.raises(ValueError, match="spread"):
        mr.solve(problem(1), method=method, precond="jacobi")
    with pytest.raises(ValueError, match="pin"):
        mr.solve(task, precond="jacobi")


@pytest.mark.parametrize("method", ["lsmr", "lsqr"])
def test_bad_bidiagonal_result_rejected(monkeypatch, method):
    def corrupt(a, b, chosen, size, n, m, iters, check, damp, tol):
        assert chosen == method and damp == 0
        assert b.shape == a.oshape and not b[-1].any()
        return b.new_zeros(a.ishape), 1, [0.0, 0.0, 1.0, 1.0, 1.0]

    monkeypatch.setattr(_least_squares, "_run", corrupt)
    with pytest.raises(
        FloatingPointError, match=f"Jacobi {method.upper()} failed original"
    ):
        mr.solve(problem(), method=method, precond="jacobi")
