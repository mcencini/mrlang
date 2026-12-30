"""Persist a numerical solver choice independently of timing and tensor identity."""

import json

import mrlang as mr
import pytest
import torch
from mrlang import _tune_least_squares as tune
from test_least_squares import problem
from test_precond import spokes


def test_policy_round_trip(monkeypatch):
    a, op, b = problem()
    plan = mr.tune_least_squares(
        op,
        b,
        damp=0.5,
        cotangent=b[:4],
        rounds=3,
        allow_normal=True,
        max_state_bytes=320,
        check=1,
    )
    payload = json.loads(json.dumps(plan.export(), allow_nan=False))

    def unexpected(*args):
        pytest.fail("must not retime a pinned method")

    monkeypatch.setattr(tune, "perf_counter_ns", unexpected)
    weights = a.clone()
    restored = mr.load_least_squares_plan(mr.Mix(weights, (4,)), payload)
    assert restored.export() == payload
    y = b.flip(0).requires_grad_()
    out = restored.solve(y)
    assert out.method == plan.method == "cg"
    torch.testing.assert_close(out.x, plan.solve(y).x)
    grad = torch.autograd.grad(out.x.abs().square().sum(), y, create_graph=True)[0]
    hv = torch.autograd.grad(grad, y, b)[0]
    a = a.cdouble()
    j = torch.linalg.solve(a.mH @ a + 0.25 * torch.eye(4), a.mH)
    torch.testing.assert_close(
        hv.cdouble(), 2 * j.mH @ j @ b.cdouble(), rtol=1e-4, atol=3e-5
    )
    weights.mul_(2)
    with pytest.raises(RuntimeError, match="retune"):
        restored.solve(y)
    with pytest.raises(RuntimeError, match="retune"):
        restored.export()


def test_policy_rejects_incompatible_inputs():
    a, op, b = problem()
    policy = mr.tune_least_squares(op, b, damp=0.5, rounds=3).export()
    for changes in (
        dict(version=2),
        dict(version=True),
        dict(method="auto"),
        dict(check=0),
        dict(method="direct", implicit=True, max_state_bytes=320),
        dict(method="lsmr", max_state_bytes=272),
        dict(extra=1),
    ):
        with pytest.raises(ValueError):
            mr.load_least_squares_plan(op, policy | changes)
    with pytest.raises(RuntimeError, match="threads"):
        mr.load_least_squares_plan(op, policy | dict(threads=policy["threads"] + 1))
    with mr.memory(budget=2**28), pytest.raises(RuntimeError, match="budget"):
        mr.load_least_squares_plan(op, policy)
    with pytest.raises(ValueError, match="encoding differs"):
        mr.load_least_squares_plan(mr.Mix(a + 1, (4,)), policy)


def test_policy_distinguishes_fft_conventions():
    b = torch.ones(4, 4, dtype=torch.complex64)
    op = mr.FFT(b.shape, 0)
    policy = mr.tune_least_squares(op, b, damp=0.5, rounds=3).export()
    for other in (op.H, mr.FFT(b.shape, 1), mr.FFT(b.shape, 0, centred=False)):
        with pytest.raises(ValueError, match="encoding differs"):
            mr.load_least_squares_plan(other, policy)


def test_policy_radial_sense():
    maps = torch.ones(2, 4, 4, dtype=torch.complex64)
    traj = spokes(4, 3)

    def make():
        return mr.NUFFT(traj.clone(), maps.shape, toeplitz=False) @ mr.Coils(
            maps.clone(), (4, 4)
        )

    a = make()
    b = torch.ones(a.oshape, dtype=maps.dtype)
    plan = mr.tune_least_squares(a, b, damp=1.0, rounds=3, allow_normal=True)
    policy = json.loads(json.dumps(plan.export()))
    loaded = mr.load_least_squares_plan(make(), policy)
    torch.testing.assert_close(loaded.solve(b).x, plan.solve(b).x)
    traj.mul_(0.9)
    with pytest.raises(ValueError, match="encoding differs"):
        mr.load_least_squares_plan(make(), policy)
