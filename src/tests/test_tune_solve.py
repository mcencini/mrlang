"""Joint fixed-encoding CPU choice, with original-equation references."""

import mrlang as mr
import pytest
import torch
from mrlang import _tune_solve as tuner
from test_least_squares import problem as matrix
from test_problem_jacobi import independent, problem


def dense(a, b, damp):
    w = a.cdouble()
    return torch.linalg.solve(
        w.mH @ w + damp**2 * torch.eye(w.shape[1], dtype=w.dtype), w.mH @ b.cdouble()
    ).cfloat()


def test_joint_candidates_and_replay():
    w, a, b = matrix()
    p = mr.LeastSquares(a, b, 0.5)
    plan = mr.tune_solve(p, samples=[b * 2j], memory="4KiB", rounds=4)
    assert plan.sample_indices == (0, 1, 0, 1)
    valid = [t for t in plan.trials if not t.rejection]
    assert plan.selected in valid
    assert {t.precision for t in valid if t.method == "direct"} == {"single", "double"}
    assert {t.method for t in valid} >= {"lsqr", "lsmr", "cg", "auto"}
    assert all(t.rejection for t in plan.trials if t.precond)
    for t in valid:
        assert len(t.times_ns) == 4 and t.peak_planned_bytes <= 4096
        assert max(t.relative_residuals) <= plan.settings.accuracy
    assert plan.tuning_ns >= sum(sum(t.times_ns) for t in plan.trials)
    y = b.conj() * 0.7
    out = plan.solve(y)
    torch.testing.assert_close(out.x, dense(w, y, 0.5), atol=1e-5, rtol=1e-4)
    assert out.peak_planned_bytes <= 4096
    with mr.memory(budget=2000):
        with pytest.raises(RuntimeError, match="retune"):
            plan.solve(y)
    w.add_(1)
    with pytest.raises(RuntimeError, match="retune|replaced"):
        plan.solve(y)


def test_paired_gradient_and_mixed_product():
    w, a, b = matrix()
    q = torch.randn(w.shape[1], dtype=b.dtype)
    p = mr.LeastSquares(a, b, 1.0)
    with torch.no_grad():
        plan = mr.tune_solve(p, cotangent=q, rounds=3)
    assert plan.settings.implicit
    assert all(t.precond is None and t.precision != "single" for t in plan.trials)
    assert all(t.rejection is None for t in plan.trials)
    y = b.conj().detach().requires_grad_()

    def gradients(x):
        (g,) = torch.autograd.grad(x.abs().square().sum(), y, create_graph=True)
        (h,) = torch.autograd.grad(g, y, b)
        return x, g, h

    torch.testing.assert_close(
        gradients(plan.solve(y).x), gradients(dense(w, y, p.damp)), atol=2e-5, rtol=5e-5
    )


def test_jacobi_candidates_and_memory():
    p = problem()
    plan = mr.tune_solve(p, rounds=3)
    jac = [t for t in plan.trials if t.precond == "jacobi" and t.rejection is None]
    assert {t.method for t in jac} == {"cg", "lsqr", "lsmr"}
    out = plan.solve(p.data)
    assert independent(p, out.x) <= 1e-5
    cap = 4 * 32_768 + p.data.nbytes
    low = mr.tune_solve(p, rounds=3, memory=cap)
    assert all(
        t.rejection for t in low.trials if t.precond or t.method in ("lsqr", "lsmr")
    )
    assert low.solve(p.data).peak_planned_bytes <= cap


def test_reject_any_bad_sample_and_keep_eligible_fallback(monkeypatch):
    _, a, b = matrix()
    p = mr.LeastSquares(a, b, 0.5)
    run = tuner.solve

    def fail(problem, **kw):
        if kw["method"] == "auto" and problem.data is not b:
            raise FloatingPointError("injected nonconvergence")
        return run(problem, **kw)

    monkeypatch.setattr(tuner, "solve", fail)
    plan = mr.tune_solve(p, samples=[b * 2], rounds=4)
    assert "sample 1" in plan.trials[0].rejection
    assert plan.selected.method != "auto"
    assert plan.solve(b).result.converged


def test_rejections():
    _, a, b = matrix()
    p = mr.LeastSquares(a, b, 0.5)
    for extra in (
        dict(rounds=True),
        dict(rounds=2),
        dict(samples=[b] * 5),
        dict(cotangent=b),
        dict(samples=[b * torch.nan]),
    ):
        with pytest.raises(ValueError):
            mr.tune_solve(p, **extra)
    with pytest.raises(RuntimeError, match="no eligible"):
        mr.tune_solve(p, memory=1)
    with pytest.raises(RuntimeError, match="stationary"):
        mr.tune_solve(mr.LeastSquares(a, torch.zeros_like(b), 0.5))
    with pytest.raises(ValueError, match="fixed"):
        mr.tune_solve(mr.LeastSquares(a, b.requires_grad_(), 0.5))


def test_timing_choice_payback_and_actual_method(monkeypatch):
    _, a, b = matrix()
    p = mr.LeastSquares(a, b, 0.5)
    elapsed = 0
    run = tuner.solve

    def measure(problem, **kw):
        nonlocal elapsed
        elapsed += 10 if kw["method"] == "lsqr" else 20
        return run(problem, **kw)

    monkeypatch.setattr(tuner, "solve", measure)
    monkeypatch.setattr(tuner, "perf_counter_ns", lambda: elapsed)
    plan = mr.tune_solve(p, rounds=3)
    assert plan.selected.method == "lsqr"
    assert all(s.method == "direct" for s in plan.trials[0].samples)
    assert all(s.method == "lsqr" for s in plan.selected.samples)
    assert plan.break_even_solves() == (plan.tuning_ns + 9) // 10
