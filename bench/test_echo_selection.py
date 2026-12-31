"""Checked automatic inner solves for a fixed stationary joint objective."""

import mrlang as mr
import pytest
import torch
from mrlang import _runtime

from bench.echo_integration import OUTER, _products, _reference
from bench.echo_selection import MODES, case, fit, local, verify

pytestmark = pytest.mark.skipif(
    _runtime.solver_library("cpu") is None, reason="needs CPU solves"
)


@pytest.mark.parametrize("early", [False, True])
def test_joint_estimates_and_derivatives(early):
    prior, t, lam, sample = case(8, early)
    inputs = prior, sample(0), t, lam
    ref = _products("reference", *inputs)
    for mode in MODES:
        values, log, *_ = fit(mode, *inputs)
        verify(values, ref, inputs)
        if mode in ("manual", "custom"):
            assert not log
            continue
        assert len(log) == OUTER
        expected = {"tight": "cg", "auto": "direct"}.get(mode, mode)
        assert all(m == expected for m, *_ in log)
        if mode == "direct":
            assert all(p == "double" for _, p, *_ in log)
        if mode == "auto":
            if early:
                assert all(p == "double" and refusals for _, p, *_, refusals in log)
            else:
                assert any(p == "single" for _, p, *_ in log)
        if mode == "tight":
            assert all(peak <= 288 * 8 * 8 and refusals for *_, peak, refusals in log)


def test_pinned_refusals_and_penalty_center():
    prior, t, lam, sample = case(8)
    y = sample(1)
    model = mr.LookLocker(t, prior.shape[1:])
    x = prior * 1.1
    problem = local(model, x, y, prior, lam)
    with pytest.raises(MemoryError, match="Mix needs"):
        mr.solve(problem, method="direct", memory=288 * 8 * 8)
    u = mr.solve(problem, method="direct", precision="double").x.real
    step = (
        prior
        - x
        + torch.stack((u[0], torch.complex(u[1], u[2]), torch.complex(u[3], u[4])))
    )
    j = model.linearize(x)
    g = j.H(model(x) - y + j(step)) + lam * (x + step - prior)
    assert g.norm(dim=0).max() < 2e-6
    with pytest.raises(ArithmeticError, match="stationarity"):
        mr.implicit_echo_fit(model, y, prior, solution=x, lam=lam)


def test_short_train_refits():
    p, t, lam, sample = case(8, True)
    y = sample(0)
    (x, first, mixed), *_ = fit("auto", p, y, t, lam)
    model = mr.LookLocker(t, p.shape[1:])
    with pytest.raises(ArithmeticError, match="ill-conditioned"):
        mr.implicit_echo_fit(model, y, p, solution=x, lam=lam, max_condition=100)
    direction = torch.linspace(-1, 1, len(t), dtype=torch.float64)
    h = 1e-5

    def loss(a, b):
        x = _reference(
            p.cdouble(), y.cdouble(), t.double() + a * direction, lam.double() + b
        )
        return x[0].real.mean()

    def slope(a):
        return (loss(a, h) - loss(a, -h)) / (2 * h)

    torch.testing.assert_close(first.double(), slope(0), rtol=5e-4, atol=1e-7)
    fd = (slope(h) - slope(-h)) / (2 * h)
    assert abs(fd) > 0.01
    torch.testing.assert_close(mixed.double() @ direction, fd, rtol=5e-4, atol=1e-6)
