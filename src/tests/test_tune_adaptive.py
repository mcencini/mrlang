"""Automatic map choice is subordinate to original-equation checks."""

import mrlang as mr
import pytest
import torch
from mrlang import _adaptive_cg as adaptive
from mrlang import _tune_adaptive as tune
from test_adaptive_cg import check, native, problem


def test_cost_screen_and_overrides(monkeypatch):
    native()
    p, matrix, rhs = problem()
    seen = []
    planner = adaptive.plan_precision

    def record(op, **kwargs):
        seen.append(op._factors()[-1]._asked)
        return planner(op, **kwargs)

    monkeypatch.setattr(adaptive, "plan_precision", record)
    auto = mr.adaptive_cg(p, accuracy=0.02)
    assert "keep full maps" in auto.decisions[0]
    full = mr.adaptive_cg(p, accuracy=0.02, map_policy="full")
    assert torch.equal(full.x, auto.x)
    compact = mr.adaptive_cg(p, accuracy=0.02, map_policy="compact")
    assert compact.corrections[0].map_storage == torch.bfloat16
    assert seen == [True, True, False]
    for out in (auto, full, compact):
        check(out, matrix, rhs, 0.02)
    p, matrix, rhs = problem(damp=0.3)
    auto = mr.adaptive_cg(p, accuracy=0.02)
    assert auto.corrections[0].map_storage == torch.bfloat16
    assert "consider BF16" in auto.decisions[0]
    check(auto, matrix, rhs, 0.02)
    with pytest.raises(ValueError, match="map_policy"):
        mr.adaptive_cg(p, map_policy="force")


def test_paired_choice_needs_amortization_and_consistency():
    def trial(cost, times):
        return tune.AdaptiveTrial(torch.bfloat16, cost, times, 0.0, 1, 0, 0)

    full = trial(10, (100, 100, 100, 100))
    fast = trial(40, (90, 90, 89, 91))
    assert not tune._select(full, fast, 3)
    assert tune._select(full, fast, 4)
    assert not tune._select(full, trial(0, (90, 110, 40, 100)), 100)
    assert not tune._select(full, trial(0, (100, 100, 100, 1)), 100)
    assert not tune._select(full, full, 100)


@pytest.mark.parametrize("choose_compact", [True, False])
def test_replay_snapshots_and_rechecks(monkeypatch, choose_compact):
    native()
    p, matrix, rhs = problem()
    monkeypatch.setattr(tune, "_select", lambda *args: choose_compact)
    plan = mr.tune_adaptive_cg(p, reuses=30, accuracy=0.02, rounds=4)
    assert plan.selected.storage == (
        torch.bfloat16 if choose_compact else torch.complex64
    )
    assert all(t.setup_ns > 0 and len(t.times_ns) == 4 for t in plan.trials)
    assert plan.trials[1].retained_bytes < plan.trials[0].retained_bytes
    assert plan.tuning_ns >= sum(sum(t.times_ns) for t in plan.trials)
    data = 2j * p.data
    p.data.zero_()
    factors = p.encoding._factors()
    factors[-1].weights.zero_()
    factors[0].weights.zero_()

    def refuse(*args, **kwargs):
        raise AssertionError("replanned on replay")

    monkeypatch.setattr(adaptive, "_passes", refuse)
    result = plan.solve(data)
    check(result, matrix, 2j * rhs, 0.02)
    assert result.corrections[0].map_storage == plan.selected.storage
    assert not plan.solve(torch.zeros_like(data)).x.any()
    with pytest.raises(ValueError, match="finite fixed"):
        plan.solve(data.requires_grad_())
    with pytest.raises(ValueError, match="finite fixed"):
        plan.solve(data.detach() * torch.nan)
    monkeypatch.setattr(tune._stream, "given_budget", lambda: -9)
    with pytest.raises(RuntimeError, match="retune"):
        plan.solve(data)


def test_calibration_guards_and_exact_storage():
    native()
    p, matrix, rhs = problem()
    for kwargs in (dict(reuses=True), dict(reuses=0), dict(reuses=3, rounds=5)):
        with pytest.raises(ValueError):
            mr.tune_adaptive_cg(p, **kwargs)
    with pytest.raises(ValueError, match="nonzero"):
        zero = mr.LeastSquares(p.encoding, torch.zeros_like(p.data), p.damp)
        mr.tune_adaptive_cg(zero, reuses=4)
    plan = mr.tune_adaptive_cg(p, accuracy=1e-10, reuses=6, rounds=4)
    assert len(plan.trials) == 1 and plan.selected.storage == torch.complex64
    check(plan.solve(p.data), matrix, rhs, 1e-10)
    mask, _, maps = p.encoding._factors()
    pinned = mr.Sense(maps.weights, mask=mask.weights, storage=torch.complex64)
    p = mr.LeastSquares(pinned, p.data, p.damp)
    plan = mr.tune_adaptive_cg(p, accuracy=0.02, reuses=30, rounds=4)
    assert len(plan.trials) == 1 and "explicit" in plan.reason
    check(plan.solve(p.data), matrix, rhs, 0.02)


def test_replay_can_rescue_without_mutating_cached_scaling(monkeypatch):
    native()
    p, matrix, rhs = problem()
    monkeypatch.setattr(tune, "_select", lambda *args: True)
    plan = mr.tune_adaptive_cg(p, accuracy=0.02, reuses=30, rounds=4)
    baseline = plan.solve(p.data)
    cg = adaptive.cg

    def reject(normal, b, **kwargs):
        if b.dtype == torch.complex64:
            return torch.zeros_like(b)
        return cg(normal, b, **kwargs)

    with monkeypatch.context() as local:
        local.setattr(adaptive, "cg", reject)
        for _ in range(2):
            out = plan.solve(p.data)
            check(out, matrix, rhs, 0.02)
            assert out.corrections[-1].arithmetic == torch.float64
            assert "switch to exact coefficients" in out.decisions
    assert torch.equal(plan.solve(p.data).x, baseline.x)


def test_tuning_requires_generated_solver_and_safe_condition(monkeypatch):
    native()
    p, _, _ = problem(damp=1e-5)
    with pytest.raises(ValueError, match="unsafe single precision"):
        mr.tune_adaptive_cg(p, reuses=10)
    p, _, _ = problem()
    monkeypatch.setattr(tune._runtime, "cpu_lines", lambda: None)
    with pytest.raises(RuntimeError, match="native CG"):
        mr.tune_adaptive_cg(p, reuses=10)
