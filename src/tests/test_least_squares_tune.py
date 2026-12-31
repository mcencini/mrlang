"""A timed method must meet the same objective and constraints on every run."""

import mrlang as mr
import pytest
import torch
from mrlang import _tune_least_squares as tune
from test_least_squares import problem


def test_repeated_acquisition():
    a, op, b = problem()
    plan = mr.tune_least_squares(op, b, damp=0.5, rounds=3, allow_normal=True)
    assert {t.method for t in plan.trials} == {"lsqr", "lsmr", "direct", "cg"}
    assert all(
        len(t.times_ns) == 3 and max(t.relative_residuals) <= plan.tol
        for t in plan.trials
    )
    assert plan.method == tune._pick(plan.trials, "direct")[0].method
    assert plan.tuning_ns >= sum(sum(t.times_ns) for t in plan.trials)
    y = b.flip(0)
    out = plan.solve(y)
    assert out.method == plan.method and out.converged
    a = a.cdouble()
    ref = torch.linalg.solve(a.mH @ a + 0.25 * torch.eye(4), a.mH @ y.cdouble())
    torch.testing.assert_close(out.x.cdouble(), ref, rtol=6e-5, atol=1e-5)


def test_ineligible_never_run(monkeypatch):
    _, op, b = problem(5, 4)
    seen = []

    def record(*args, **opts):
        seen.append(opts["method"])
        return mr.least_squares(*args, **opts)

    monkeypatch.setattr(tune, "least_squares", record)
    plan = mr.tune_least_squares(op, b, damp=0.5, max_state_bytes=208, rounds=3)
    assert seen == ["lsqr"] * 4
    assert plan.break_even() is None and plan.paired_savings_ns == (0, 0, 0)
    assert plan.break_even_batches() is None
    assert all(t.rejection for t in plan.trials if t.method != "lsqr")
    seen.clear()
    plan = mr.tune_least_squares(
        op, b, damp=0.5, max_state_bytes=168, rounds=3, allow_normal=True
    )
    assert seen == ["cg"] * 4
    with pytest.raises(MemoryError):
        mr.tune_least_squares(op, b, damp=0.5, max_state_bytes=167, allow_normal=True)


def test_reject_one_late_miss_and_recheck_replay(monkeypatch):
    _, op, b = problem()
    counts = {"lsmr": 0, "lsqr": 0}

    def sometimes(*args, **opts):
        method = opts["method"]
        counts[method] += 1
        result = mr.least_squares(*args, **opts)
        return result._replace(
            converged=counts[method] < (3 if method == "lsmr" else 5)
        )

    monkeypatch.setattr(tune, "least_squares", sometimes)
    plan = mr.tune_least_squares(op, b, damp=0.5, rounds=3)
    assert counts == {"lsmr": 3, "lsqr": 4}
    assert plan.break_even() is None and plan.paired_savings_ns == ()
    assert plan.break_even_batches() is None
    assert plan.method == "lsqr"
    assert next(t for t in plan.trials if t.method == "lsmr").median_ns is None
    with pytest.raises(RuntimeError, match="did not converge"):
        plan.solve(b)


def test_plan_guards():
    a, op, b = problem()
    with pytest.raises(RuntimeError, match="no converged"):
        mr.tune_least_squares(op, b, iters=1)
    with pytest.raises(ValueError, match="stationary"):
        mr.tune_least_squares(op, b * 0)
    with pytest.raises(ValueError, match="rounds"):
        mr.tune_least_squares(op, b, rounds=1)
    plan = mr.tune_least_squares(op, b, rounds=3)
    with mr.memory(budget=1024**3):
        with pytest.raises(RuntimeError, match="memory budget"):
            plan.solve(b)
    a.add_(1)
    with pytest.raises(RuntimeError, match="weights"):
        plan.solve(b)


def test_noisy_and_repeatable_wins():
    def trial(name, *times):
        return tune.Trial(name, times, (), (), None)

    base = trial("cg", 10, 10, 10, 10, 10)
    noisy = trial("lsqr", 1, 1, 1, 20, 20)
    steady = trial("lsmr", 5, 6, 7, 8, 11)
    assert tune._pick([base, noisy], "cg")[0] is base
    assert tune._pick([base, noisy, steady], "cg")[0] is steady
    assert tune._pick([noisy, steady], "cg")[0] is noisy
    # Of two candidates of one method the first is the choice of structure.
    twin = trial("cg", *noisy.times_ns)
    assert tune._pick([base, twin], "cg")[0] is base


def test_radial_recursive_residual_margin():
    from test_precond import disc, spokes

    a = mr.NUFFT(spokes(32, 40), (32, 32), toeplitz=False)
    b = a(disc(32))
    g = torch.Generator().manual_seed(259)
    # The second and fourteenth data sets stopped too early in an optimized
    # CPU build when CG used the exact target on its recursive estimate.
    for _ in range(15):
        y = b + 0.01 * torch.randn(b.shape, generator=g, dtype=b.dtype)
        out = mr.least_squares(a, y, method="cg", damp=0.5, tol=1e-5)
        r = a.H(a(out.x) - y) + 0.25 * out.x
        assert out.converged
        assert r.cdouble().norm() <= 1e-5 * a.H(y).cdouble().norm()


def test_cartesian_check_selection(monkeypatch):
    from test_precond import disc, smooth_maps

    c = mr.Coils(smooth_maps(4, 16, 16), (16, 16))
    a = mr.FFT(c.oshape, (1, 2)) @ c
    b = a(disc(16))
    clock = 0
    calls = []

    def timed(*args, **opts):
        nonlocal clock
        key = opts["method"], opts["check"]
        calls.append(key)
        clock += 1 if key == ("lsqr", 1) else 10
        return mr.least_squares(*args, **opts)

    monkeypatch.setattr(tune, "least_squares", timed)
    monkeypatch.setattr(tune, "_clock", lambda: clock)
    plan = mr.tune_least_squares(
        a, b, damp=0.5, check="auto", rounds=3, allow_normal=True
    )
    assert (plan.method, plan.check) == ("lsqr", 1)
    assert all(calls.count((t.method, t.check)) == 4 for t in plan.trials)
    assert calls.count(("direct", 5)) == 4 and ("direct", 1) not in calls
    assert plan.solve(b * 2).iterations == 1
    assert calls[-1] == ("lsqr", 1)
    calls.clear()
    fixed = mr.tune_least_squares(a, b, damp=0.5, check=3, rounds=3)
    assert fixed.check == 3 and all(k == 3 for _, k in calls)
    with pytest.raises(ValueError, match="check"):
        mr.tune_least_squares(a, b, check="other")


def test_long_radial_check_selection():
    from test_precond import disc, spokes

    a = mr.NUFFT(spokes(32, 40), (32, 32), toeplitz=False)
    b = a(disc(32))
    plan = mr.tune_least_squares(a, b, damp=0.5, check="auto", rounds=3)
    assert {(t.method, t.check) for t in plan.trials if not t.rejection} == {
        (m, k) for m in ("lsqr", "lsmr") for k in (5, 10)
    }
    out = plan.solve(b)
    assert out.normal_residual <= plan.tol * out.initial_normal_residual


def test_replaced_weight_with_same_version():
    _, op, b = problem()
    plan = mr.tune_least_squares(op, b, damp=0.5, rounds=3)
    y = b.clone().requires_grad_()
    x = mr.least_squares(op, y, method="lsqr", implicit=True, damp=0.5).x
    changed = torch.zeros_like(op.weights)
    assert changed._version == op.weights._version
    op.weights = changed
    with pytest.raises(RuntimeError, match="tensor replaced"):
        plan.solve(b)
    with pytest.raises(RuntimeError, match="tensor replaced"):
        torch.autograd.grad(x.real.sum(), y)


def test_replaced_trajectory():
    from test_precond import disc, spokes

    a = mr.NUFFT(spokes(32, 40), (32, 32), toeplitz=False)
    b = a(disc(32))
    plan = mr.tune_least_squares(a, b, damp=0.5, rounds=3)
    a.traj = a.traj.clone()
    with pytest.raises(RuntimeError, match="tensor replaced"):
        plan.solve(b)


def test_tune_implicit_reverse_budget():
    a, op, b = problem()
    g = b[:4].clone()
    opts = dict(damp=0.5, check=1, cotangent=g, rounds=3)
    # LSQR needs 272 bytes for the primal and 352 for its adjoint.
    with pytest.raises(MemoryError):
        mr.tune_least_squares(op, b, max_state_bytes=351, **opts)
    plan = mr.tune_least_squares(op, b, max_state_bytes=352, **opts)
    assert plan.implicit and plan.method == "lsqr"
    (trial,) = (t for t in plan.trials if not t.rejection)
    assert len(trial.adjoint_iterations) == 3
    assert max(trial.adjoint_relative_residuals) <= plan.tol
    y = b.flip(0).requires_grad_()
    x = plan.solve(y).x
    grad = torch.autograd.grad(x.abs().square().sum(), y, create_graph=True)[0]
    hvp = torch.autograd.grad(grad, y, b)[0]
    a = a.cdouble()
    j = torch.linalg.solve(a.mH @ a + 0.25 * torch.eye(4), a.mH)
    torch.testing.assert_close(
        hvp.cdouble(), 2 * j.mH @ j @ b.cdouble(), rtol=6e-5, atol=1e-5
    )


def test_tune_implicit_uses_both_times(monkeypatch):
    _, op, b = problem()
    clock = 0

    def timed(a, data, **opts):
        nonlocal clock
        forward = data is b
        clock += (1 if forward else 20) if opts["method"] == "lsmr" else 4
        return mr.least_squares(a, data, **opts)

    monkeypatch.setattr(tune, "_clock", lambda: clock)
    monkeypatch.setattr(tune, "least_squares", timed)
    plan = mr.tune_least_squares(op, b, damp=0.5, rounds=3, cotangent=b[:4])
    assert plan.method == "lsqr"
    assert {t.method: t.median_ns for t in plan.trials if not t.rejection} == {
        "lsmr": 21,
        "lsqr": 8,
    }


def test_tune_implicit_invalid_or_failed_reverse():
    _, op, b = problem()
    for bad in (b, b[:4].requires_grad_(), b[:4] * 0):
        with pytest.raises(ValueError):
            mr.tune_least_squares(op, b, damp=0.5, cotangent=bad)
    with pytest.raises(ValueError, match="positive damping"):
        mr.tune_least_squares(op, b, cotangent=b[:4])
    # One singular direction in the data, two in the cotangent.
    a = mr.Diagonal(torch.tensor([1.0, 2.0]))
    y = torch.tensor([1.0, 0.0], dtype=torch.complex64)
    with pytest.raises(RuntimeError, match="adjoint"):
        mr.tune_least_squares(a, y, cotangent=torch.ones_like(y), damp=0.5, iters=1)


def test_break_even_uses_paired_savings_and_full_cost(monkeypatch):
    _, op, b = problem()
    clock = 0
    # Include the warmup. Four of five timed pairs favor LSQR.
    costs = {
        "lsmr": iter([200, 100, 100, 100, 100, 100]),
        "lsqr": iter([100, 110, 99, 90, 88, 85]),
    }

    def timed(*args, **opts):
        nonlocal clock
        clock += next(costs[opts["method"]])
        return mr.least_squares(*args, **opts)

    monkeypatch.setattr(tune, "_clock", lambda: clock)
    monkeypatch.setattr(tune, "least_squares", timed)
    plan = mr.tune_least_squares(op, b, damp=0.5)
    assert plan.baseline.method == "lsmr" and plan.method == "lsqr"
    assert plan.paired_savings_ns == (-10, 1, 10, 12, 15)
    assert plan.tuning_ns == 1272
    assert plan.break_even() == 128
    assert plan.break_even(conservative=True) == 1272
    # The full batch saves 28 ns. Even 45 batches fall short of calibration.
    assert plan.break_even_batches() == 46


@pytest.mark.parametrize("slow", [140, 180])
def test_one_costly_acquisition_can_erase_four_wins(monkeypatch, slow):
    _, op, b = problem()
    data = [b.roll(i, 0) for i in range(5)]
    clock = 0

    def timed(a, y, **opts):
        nonlocal clock
        clock += 100 if opts["method"] == "lsmr" else (slow if y is data[-1] else 90)
        return mr.least_squares(a, y, **opts)

    monkeypatch.setattr(tune, "_clock", lambda: clock)
    monkeypatch.setattr(tune, "least_squares", timed)
    plan = mr.tune_least_squares(op, data, damp=0.5)
    assert plan.method == plan.baseline.method == "lsmr"
    assert "total time" in plan.reason
    rival = next(t for t in plan.trials if t.method == "lsqr")
    assert rival.times_ns == (90, 90, 90, 90, slow)
    assert rival.median_ns < plan.baseline.median_ns
    assert plan.break_even_batches() is None
    assert plan.solve(b).converged


def test_costly_median_winner_does_not_hide_another_candidate():
    base = tune.Trial("cg", (10,) * 5, (), (), None)
    slow = tune.Trial("lsqr", (1, 1, 1, 1, 50), (), (), None)
    fast = tune.Trial("lsmr", (5, 6, 7, 8, 11), (), (), None)
    assert tune._pick([base, slow, fast], "cg")[0] is fast


def test_multi_acquisition_rejects_easy_only_method():
    op = mr.Diagonal(torch.tensor([1.0, 2.0]))
    easy = torch.tensor([1.0, 0.0], dtype=torch.complex64)
    hard = torch.ones_like(easy)
    options = dict(damp=0.5, check=1, iters=1, rounds=3)
    single = mr.tune_least_squares(op, easy, **options)
    with pytest.raises(RuntimeError, match="did not converge"):
        single.solve(hard)
    with pytest.raises(RuntimeError, match="primal on sample 1"):
        mr.tune_least_squares(op, [easy, hard], **options)
    plan = mr.tune_least_squares(op, [easy, hard], allow_normal=True, **options)
    assert plan.method == "direct"
    assert all("sample 1" in t.rejection for t in plan.trials if t.method != "direct")
    torch.testing.assert_close(
        plan.solve(hard).x, torch.tensor([1 / 1.25, 2 / 4.25], dtype=hard.dtype)
    )
    with pytest.raises(RuntimeError, match="adjoint on sample 1"):
        mr.tune_least_squares(op, (easy, easy), cotangent=(easy, hard), **options)


def test_matched_acquisition_rounds(monkeypatch):
    _, op, b = problem()
    data = [b, b.flip(0)]
    gradients = [b[:4], b[-4:]]
    seen = {"lsqr": [], "lsmr": []}

    def record(a, y, **opts):
        seen[opts["method"]].append(id(y))
        return mr.least_squares(a, y, **opts)

    monkeypatch.setattr(tune, "least_squares", record)
    plan = mr.tune_least_squares(op, data, cotangent=gradients, damp=0.5, rounds=4)
    assert plan.sample_indices == (0, 1, 0, 1)
    expected = [
        id(v) for i in (0, *plan.sample_indices) for v in (data[i], gradients[i])
    ]
    assert seen["lsqr"] == seen["lsmr"] == expected
    for invalid in ([], data * 3):
        with pytest.raises(ValueError, match="acquisitions"):
            mr.tune_least_squares(op, invalid, rounds=4)
    with pytest.raises(ValueError, match="one cotangent"):
        mr.tune_least_squares(op, data, cotangent=gradients[:1], damp=0.5)
    with pytest.raises(ValueError, match="fixed"):
        mr.tune_least_squares(op, [b, b.clone().requires_grad_()])


def test_implicit_cg_fits_below_lsqr_reverse_cap():
    a, op, b = problem()
    opts = dict(damp=0.5, check=1, allow_normal=True, tol=2e-6)
    # Four data vectors and one image in reverse. LSQR would need 352.
    with pytest.raises(MemoryError):
        mr.tune_least_squares(op, b, cotangent=b[:4], max_state_bytes=319, **opts)
    plan = mr.tune_least_squares(
        op, b, cotangent=b[:4], rounds=3, max_state_bytes=320, **opts
    )
    assert plan.method == "cg" and plan.implicit
    (trial,) = (t for t in plan.trials if not t.rejection)
    assert len(trial.adjoint_iterations) == 3
    assert max(trial.adjoint_relative_residuals) <= plan.tol
    y = b.clone().requires_grad_()
    result = plan.solve(y)
    assert result.state_bytes == 200
    grad = torch.autograd.grad(result.x.abs().square().sum(), y, create_graph=True)[0]
    hv = torch.autograd.grad(grad, y, b)[0]
    a = a.cdouble()
    j = torch.linalg.solve(a.mH @ a + 0.25 * torch.eye(4), a.mH)
    torch.testing.assert_close(
        hv.cdouble(), 2 * j.mH @ j @ b.cdouble(), rtol=6e-5, atol=1e-5
    )


def test_implicit_cg_refuses_truncated_adjoint():
    _, op, b = problem()
    y = torch.zeros_like(b, requires_grad=True)
    result = mr.least_squares(op, y, method="cg", implicit=True, damp=0.5, iters=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        result.x.real.sum().backward()
