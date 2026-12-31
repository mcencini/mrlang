"""Numerical replay across equivalent CPU encodings, independent of timing."""

import json
from dataclasses import replace

import mrlang as mr
import pytest
import torch
from mrlang import _tune_solve as tuner
from test_least_squares import problem
from test_problem_jacobi import independent
from test_problem_jacobi import problem as cartesian
from test_temporal_solve import ref
from test_tune_toeplitz import prefer_convolution
from test_tune_toeplitz import problem as radial


def save(plan):
    return json.loads(json.dumps(plan.export(), allow_nan=False))


def no_clock(*args):
    pytest.fail("replay must not recalibrate")


@pytest.mark.parametrize(
    "method,precision",
    [
        ("auto", "auto"),
        ("cg", "auto"),
        ("lsmr", "auto"),
        ("lsqr", "auto"),
        ("direct", "double"),
        ("direct", "single"),
    ],
)
def test_replay_actual_choice(monkeypatch, method, precision):
    w, a, b = problem()
    plan = mr.tune_solve(mr.LeastSquares(a, b, 0.75), rounds=3, memory="8KiB")
    trial = next(
        t
        for t in plan.trials
        if (t.method, t.precision) == (method, precision) and not t.precond
    )
    assert trial.rejection is None
    payload = save(replace(plan, selected=trial))
    assert payload["choice"]["method"] == trial.samples[0].method != "auto"
    monkeypatch.setattr(tuner, "perf_counter_ns", no_clock)
    copy = w.clone()
    loaded = mr.load_solve_plan(mr.Mix(copy, (4,)), payload)
    assert save(loaded) == payload
    data = b.flip(0)
    out = loaded.solve(data)
    assert (
        out.result.method == trial.samples[0].method
        and out.precision == trial.samples[0].precision
    )
    assert out.peak_planned_bytes <= 8192
    matrix = w.cdouble()
    expected = torch.linalg.solve(
        matrix.mH @ matrix + 0.75**2 * torch.eye(4), matrix.mH @ data.cdouble()
    )
    torch.testing.assert_close(out.x.cdouble(), expected, rtol=1e-4, atol=1e-5)
    copy.mul_(2)
    with pytest.raises(RuntimeError, match="retune|replaced"):
        loaded.solve(data)
    with pytest.raises(RuntimeError, match="retune|replaced"):
        loaded.export()


def test_jacobi_locks_and_inconsistent_auto():
    p = cartesian()
    plan = mr.tune_solve(p, rounds=3)
    for t in plan.trials:
        if not t.precond:
            continue
        assert not t.rejection
        restored = mr.load_solve_plan(p.encoding, save(replace(plan, selected=t)))
        out = restored.solve(2j * p.data)
        assert out.result.method == t.method and "Jacobi" in out.result.reason
        assert (
            independent(mr.LeastSquares(p.encoding, 2j * p.data, p.damp), out.x) < 1e-5
        )
    trial = plan.trials[0]
    changed = trial.samples[0]._replace(method="direct", precision="double")
    with pytest.raises(ValueError, match="data-dependent"):
        replace(
            plan, selected=replace(trial, samples=(*trial.samples, changed))
        ).export()


def test_convolution_restore_and_reject_changed_psf(monkeypatch):
    p, _ = radial()
    prefer_convolution(monkeypatch)
    q = torch.ones(p.encoding.ishape, dtype=p.data.dtype)
    plan = mr.tune_solve(
        p, rounds=3, accuracy=3e-6, check=1, try_toeplitz=True, cotangent=q
    )
    payload = save(plan)
    assert payload["choice"]["toeplitz"]
    monkeypatch.setattr(tuner, "perf_counter_ns", no_clock)
    fresh, (m, k, w, v) = radial()
    loaded = mr.load_solve_plan(fresh.encoding, payload)
    b = fresh.data.flip(-1).requires_grad_()
    out = loaded.solve(b)
    assert "Toeplitz" in out.result.reason
    exact = ref(b.cdouble(), m.cdouble(), k.double(), w.cdouble(), v.cdouble())

    def products(x):
        (g,) = torch.autograd.grad(x.abs().square().sum(), b, create_graph=True)
        (h,) = torch.autograd.grad(g, b, p.data)
        return g, h

    torch.testing.assert_close(products(out.x), products(exact), rtol=3e-5, atol=5e-6)
    changed = mr.Sense(
        m,
        traj=k,
        weights=w,
        basis=v,
        toeplitz=False,
        tolerance=1e-6,
        upsampling=2,
        psf_tolerance=1e-4,
        psf_upsampling=2,
    )
    with pytest.raises(ValueError, match="encoding differs"):
        mr.load_solve_plan(changed, payload)
    w.mul_(0.5)
    with pytest.raises(RuntimeError, match="retune|replaced"):
        loaded.solve(b)


def test_schema_settings_and_context():
    w, a, b = problem()
    payload = save(mr.tune_solve(mr.LeastSquares(a, b, 0.5), rounds=3))
    choice = payload["choice"]
    for changes in (
        dict(version=True),
        dict(version=2),
        dict(device="cuda"),
        dict(other=3),
        dict(choice=choice | dict(method="auto")),
        dict(choice=choice | dict(precond="auto")),
        dict(choice=choice | dict(toeplitz=1)),
        dict(settings=payload["settings"] | dict(check=0)),
        dict(settings=payload["settings"] | dict(damp=0)),
        dict(settings=payload["settings"] | dict(implicit=1)),
    ):
        with pytest.raises(ValueError):
            mr.load_solve_plan(a, payload | changes)
    for different in (mr.Mix(w + 1, (4,)), mr.Mix(w[:5], (4,))):
        with pytest.raises(ValueError, match="encoding differs"):
            mr.load_solve_plan(different, payload)
    with pytest.raises(RuntimeError, match="threads"):
        mr.load_solve_plan(a, payload | dict(threads=payload["threads"] + 1))
    with mr.memory(budget=2**24), pytest.raises(RuntimeError, match="budget"):
        mr.load_solve_plan(a, payload)
