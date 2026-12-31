"""Opt-in convolution trials for fixed CPU sample locations and bases."""

import mrlang as mr
import pytest
import torch
from mrlang import _tune_solve as tune
from test_temporal_solve import basis_values, ref
from test_trainable_nufft_solve import inputs


def problem():
    b, m, k, w = inputs()
    v = basis_values()
    a = mr.Sense(
        m,
        traj=k,
        weights=w,
        basis=v,
        toeplitz=False,
        tolerance=1e-6,
        upsampling=2,
        psf_tolerance=1e-6,
        psf_upsampling=2,
    )
    return mr.LeastSquares(a, b, 3), (m, k, w, v)


def prefer_convolution(monkeypatch):
    # Exercise the selected replay independent of host speed.
    elapsed = 0
    run = tune.solve

    def measure(p, **kwargs):
        nonlocal elapsed
        elapsed += 1 if p.encoding._factors()[0].toeplitz else 10
        return run(p, **kwargs)

    monkeypatch.setattr(tune, "solve", measure)
    monkeypatch.setattr(tune, "perf_counter_ns", lambda: elapsed)


@pytest.mark.parametrize("target", ["maps", "points", "weights", "basis"])
def test_data_products_and_retained_sources(monkeypatch, target):
    p, (m, k, w, v) = problem()
    normal = p.encoding.N
    q = torch.ones(p.encoding.ishape, dtype=p.data.dtype)
    before = normal(q)
    prefer_convolution(monkeypatch)
    plan = mr.tune_solve(
        p, try_toeplitz=True, cotangent=q, rounds=3, accuracy=3e-6, check=1
    )
    assert plan.selected.toeplitz and plan.selected.method == "cg"
    assert p.encoding.N is normal and not p.encoding._factors()[0].toeplitz
    torch.testing.assert_close(normal(q), before)
    b = (2j * p.data).requires_grad_()
    out = plan.solve(b)
    assert "Toeplitz" in out.result.reason
    exact = ref(b.cdouble(), m.cdouble(), k.double(), w.cdouble(), v.cdouble())
    torch.testing.assert_close(out.x.cdouble(), exact, rtol=2e-5, atol=2e-6)

    def products(x):
        (g,) = torch.autograd.grad(x.abs().square().sum(), b, create_graph=True)
        (h,) = torch.autograd.grad(g, b, p.data)
        return g, h

    torch.testing.assert_close(products(out.x), products(exact), rtol=3e-5, atol=5e-6)
    source = dict(maps=m, points=k, weights=w, basis=v)[target]
    stale = plan.solve(b).x
    source.mul_(0.7)
    with pytest.raises(RuntimeError, match="modified|replaced"):
        stale.real.sum().backward()
    with pytest.raises(RuntimeError, match="retune|replaced"):
        plan.solve(b)


def test_trial_failure_on_second_acquisition(monkeypatch):
    p, _ = problem()
    run = tune.solve

    def miss(task, **kwargs):
        if task.encoding._factors()[0].toeplitz and task.data is not p.data:
            raise FloatingPointError("original residual")
        return run(task, **kwargs)

    monkeypatch.setattr(tune, "solve", miss)
    plan = mr.tune_solve(p, try_toeplitz=True, rounds=3, samples=[2 * p.data])
    trial = next(t for t in plan.trials if t.toeplitz)
    assert "sample 1" in trial.rejection and not plan.selected.toeplitz
    assert plan.solve(3 * p.data).result.converged


def test_standalone_and_limits(monkeypatch):
    b, _, k, w = inputs()
    a = mr.NUFFT(k, (3, 4), weights=w, toeplitz=False, tolerance=1e-6, upsampling=2)
    p = mr.LeastSquares(a, b[0], 3)
    with pytest.raises(ValueError, match="bool"):
        mr.tune_solve(p, try_toeplitz="yes")
    prefer_convolution(monkeypatch)
    plan = mr.tune_solve(p, rounds=3)
    assert all(not t.toeplitz for t in plan.trials)
    cap = 4 * 3 * 4 * 8 + b[0].nbytes
    tuned = mr.tune_solve(p, rounds=3, try_toeplitz=True, memory=cap)
    assert tuned.selected.toeplitz and tuned.solve(b[0]).peak_planned_bytes <= cap
    with pytest.raises(RuntimeError, match="no eligible"):
        mr.tune_solve(p, rounds=3, try_toeplitz=True, memory=1)
