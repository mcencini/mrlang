from dataclasses import replace

import mrlang as mr
import pytest
import torch
from test_least_squares import problem


def test_workload():
    w, a, b = problem()
    p = mr.LeastSquares(a, b, 0.5)
    cot = torch.ones(4, dtype=b.dtype)
    t = mr.tune_solve(p, rounds=3, cotangent=cot, check=1)
    times = {"cg": (20, 20, 20), "lsqr": (5, 5, 41), "lsmr": (10, 10, 10)}
    t = replace(
        t,
        trials=tuple(
            replace(r, times_ns=times.get(r.method, r.times_ns)) for r in t.trials
        ),
    )

    def measure(policy):
        assert not policy.selected.rejection
        return {
            "cg": mr.SolveCosts(100),
            "lsqr": mr.SolveCosts(101),
            "lsmr": mr.SolveCosts(90, 100, 2, 10**9),
        }.get(policy.selected.method)

    def pick(n, budget=100, risk="mean"):
        return t.for_workload(n, budget=budget, risk=risk, measure=measure)

    assert pick(1).selected.method == "cg"
    assert pick(1, 101).selected.method == "lsqr"
    assert pick(1, 101, "worst").selected.method == "cg"
    plan = pick(30)
    assert plan.selected.method == "lsmr"
    assert plan.estimate.expected_ns == 460
    assert plan.estimate.transfer_ns == 2
    assert any(r.rejection == "total peak exceeds budget" for r in plan.estimates)
    with pytest.raises(MemoryError):
        pick(10, 89)
    data = b.requires_grad_()
    x = plan.solve(data).x
    (g,) = torch.autograd.grad(x, data, cot)
    c = w.cdouble()
    ref = torch.linalg.solve(c.mH @ c + 0.25 * torch.eye(4), c.mH)
    torch.testing.assert_close(
        g.cdouble(), ref.mH @ cot.cdouble(), atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(mr.load_solve_plan(a, plan.export()).solve(data).x, x)
    w.add_(1)
    with pytest.raises(RuntimeError):
        plan.solve(data)


@pytest.mark.parametrize("args", [(0,), (-1,), (1, False), (1, 0, 1), (1, 0, 1, 0)])
def test_bad_inputs(args):
    with pytest.raises(ValueError):
        mr.SolveCosts(*args)
