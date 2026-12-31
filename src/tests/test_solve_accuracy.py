"""Accuracy on calibration images and delegation with the solver fixed."""

import json

import mrlang as mr
import pytest
import torch
from mrlang import _tune_solve as tuner
from test_least_squares import problem
from test_problem_jacobi import problem as cartesian


def ill_conditioned():
    s = torch.tensor([1, 0.001], dtype=torch.complex64)
    op = mr.Mix(torch.diag(s), (2,))
    damp = 0.001
    b = s * (1 + 2j)
    ref = s.cdouble().conj() * b.cdouble() / (s.cdouble().abs().square() + damp**2)
    return mr.LeastSquares(op, b, damp), ref


def test_small_normal_residual_does_not_certify_the_image():
    p, ref = ill_conditioned()
    cg = mr.solve(p, method="cg", check=1)
    assert cg.result.converged
    assert cg.result.normal_residual <= 1e-5 * cg.result.initial_normal_residual
    assert torch.dist(cg.x, ref) / ref.norm() > 0.4
    options = dict(rounds=3, check=1, references=[ref], max_image_error=0.01)
    plan = mr.tune_solve(p, **options)
    trial = next(t for t in plan.trials if t.method == "cg" and not t.precond)
    assert "relative image error" in trial.rejection
    assert plan.max_image_error == 0.01
    for sample in plan.selected.samples:
        assert sample.relative_image_error <= 0.01
    assert torch.dist(plan.solve(p.data).x, ref) / ref.norm() <= 0.01
    with pytest.raises(RuntimeError, match="relative image error"):
        mr.tune_solve(p, method="cg", **options)


@pytest.mark.parametrize("method", ["direct", "cg", "lsqr", "lsmr"])
def test_locked_method_never_times_or_replays_a_different_solver(method, monkeypatch):
    _, a, b = problem()
    p = mr.LeastSquares(a, b, 0.5)
    run = tuner.solve

    def pinned(problem, **kwargs):
        assert kwargs["method"] == method
        return run(problem, **kwargs)

    monkeypatch.setattr(tuner, "solve", pinned)
    plan = mr.tune_solve(p, method=method, rounds=3)
    assert all(t.method == method for t in plan.trials)
    assert all(s.relative_image_error is None for s in plan.selected.samples)
    assert plan.solve(b).result.method == method
    saved = json.loads(json.dumps(plan.export()))
    assert mr.load_solve_plan(a, saved).solve(-b).result.method == method


def test_pinned_solver_can_choose_scaling_after_plain_refusal(monkeypatch):
    task = cartesian()
    run = tuner.solve

    def scaled(problem, **kwargs):
        assert kwargs["method"] == "cg"
        if not kwargs["precond"]:
            raise FloatingPointError("unscaled failure")
        return run(problem, **kwargs)

    monkeypatch.setattr(tuner, "solve", scaled)
    plan = mr.tune_solve(task, method="cg", rounds=3)
    assert "unscaled failure" in plan.trials[0].rejection
    assert plan.selected.precond == "jacobi"
    assert "Jacobi" in plan.solve(task.data).result.reason
    assert plan.break_even_solves() is None


def test_reference_order_and_calibration_cost(monkeypatch):
    p, ref = ill_conditioned()
    elapsed = 0
    check = tuner._check_image
    run = tuner.solve

    def measure(*args, **kwargs):
        nonlocal elapsed
        elapsed += 10
        return run(*args, **kwargs)

    def verify(*args):
        nonlocal elapsed
        elapsed += 1000
        return check(*args)

    monkeypatch.setattr(tuner, "_check_image", verify)
    monkeypatch.setattr(tuner, "solve", measure)
    monkeypatch.setattr(tuner, "perf_counter_ns", lambda: elapsed)
    options = dict(
        method="direct", rounds=4, samples=[2j * p.data], max_image_error=0.01
    )
    plan = mr.tune_solve(p, references=[ref.cfloat(), 2j * ref], **options)
    assert plan.selected.times_ns == (10,) * 4
    assert plan.tuning_ns >= 4 * 1010
    monkeypatch.setattr(tuner, "_check_image", lambda *args: pytest.fail("recheck"))
    assert plan.solve(-p.data).result.converged
    monkeypatch.setattr(tuner, "_check_image", verify)
    with pytest.raises(RuntimeError, match="sample 1: relative image error"):
        mr.tune_solve(p, references=[ref, ref], **options)


def test_invalid_controls():
    p, ref = ill_conditioned()
    for image in (
        ref.real,
        ref[:1],
        ref * 0,
        ref * torch.inf,
        ref.clone().requires_grad_(),
    ):
        with pytest.raises(ValueError, match="reference"):
            mr.tune_solve(p, references=[image], max_image_error=0.1)
    for extra in (
        dict(method="other"),
        dict(method="lsmr", try_toeplitz=True),
        dict(max_image_error=0.1),
        dict(references=[ref]),
        dict(references=[ref], max_image_error=True),
        dict(references=[ref], max_image_error=float("nan")),
        dict(references=[ref], max_image_error=0.1, samples=[p.data]),
    ):
        with pytest.raises(ValueError):
            mr.tune_solve(p, **extra)
