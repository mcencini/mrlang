"""Matrix-free second derivatives of compiled voxel equations."""

import mrlang as mr
import pytest
import torch
from mrlang import _formula


@pytest.fixture(autouse=True)
def native():
    if _formula.formula_library("cpu") is None:
        pytest.skip("needs native CPU formula programs")


def _signal(x):
    # Complex amplitude, rate and a spatially varying phase.
    a, b, r, phase = (x[..., k : k + 1] for k in range(4))
    t = torch.tensor([0.1, 0.3, 0.75, 1.25], dtype=x.dtype, device=x.device)
    return torch.complex(a, b) * torch.exp(-r * t) * torch.cos(phase * t)


def _rule(x, d):
    a, b, r, phase = (x[..., k : k + 1] for k in range(4))
    da, db, dr, dp = (d[..., k : k + 1] for k in range(4))
    t = torch.tensor([0.1, 0.3, 0.75, 1.25], dtype=x.dtype, device=x.device)
    amp = torch.complex(a, b)
    return torch.exp(-r * t) * (
        (torch.complex(da, db) - amp * t * dr) * torch.cos(phase * t)
        - amp * t * dp * torch.sin(phase * t)
    )


@pytest.mark.parametrize("manual", [False, True])
def test_native_mixed_and_residual_curvature(manual, monkeypatch, derivative_device):
    def no_matrix(*args):
        pytest.fail("unexpected dense Jacobian")

    monkeypatch.setattr(_formula.Formula, "matrix", no_matrix)
    gen = torch.Generator().manual_seed(294)
    x = torch.rand(3, 5, 4, generator=gen).transpose(0, 1)
    d, v = torch.randn(2, *x.shape, generator=gen)
    y = torch.randn(4, 5, 3, dtype=torch.complex64, generator=gen)

    x, d, v, y = (t.to(derivative_device) for t in (x, d, v, y))
    model = mr.SignalModel(_signal)
    how = {"jvp": _rule} if manual else {}
    second = model.second_order(x, d, **how)
    assert isinstance(second, _formula.Derivative)
    mixed = second(v)
    # Symmetry and real pairing with a complex cotangent.
    swapped = model.second_order(x, v, **how)
    torch.testing.assert_close(mixed, swapped(d), rtol=5e-5, atol=2e-6)
    torch.testing.assert_close(second.N(v), second.H(mixed), rtol=5e-5, atol=2e-6)
    lhs = (mixed.conj() * y).real.sum()
    torch.testing.assert_close(lhs, (second.H(y) * v).sum(), rtol=5e-5, atol=2e-6)

    # Exact least-squares Hessian includes a nonvanishing weighted model term.
    j = model.linearize(x)
    gn = j.H(j(d))
    correction = second.H(model(x) - y)
    assert correction.norm() > 0.05 * gn.norm()

    # Differentiate the original double expression in reverse twice.
    point, direction, probe = x, d, v
    x, d, v, y = (t.cpu() for t in (x, d, v, y))
    gn, correction, mixed = gn.cpu(), correction.cpu(), mixed.cpu()
    p = x.double().requires_grad_()
    pred = _signal(p).movedim(-1, 0)
    objective = (pred - y.cdouble()).abs().square().sum() / 2
    (gradient,) = torch.autograd.grad(objective, p, create_graph=True)
    (expected,) = torch.autograd.grad(gradient, p, d.double())
    torch.testing.assert_close(gn + correction, expected.float(), rtol=8e-5, atol=3e-6)

    # Independently difference the two input directions at fixed weights.
    def sample(a, b):
        return _signal(p.detach() + a * d.double() + b * v.double()).movedim(-1, 0)

    h = 1e-4
    reference = (sample(h, h) - sample(h, -h) - sample(-h, h) + sample(-h, -h)) / (
        4 * h * h
    )
    torch.testing.assert_close(mixed, reference.cfloat(), rtol=5e-5, atol=2e-6)
    # Later edits of the caller's point and direction cannot move the snapshot.
    point.zero_()
    direction.zero_()
    after = second(probe)
    assert after.device == probe.device
    torch.testing.assert_close(after.cpu(), mixed)


def test_user_equation_and_guards():
    x = torch.ones(5, 2)
    d = 2 * x
    model = mr.SignalModel(lambda p: p * 3)
    assert not model.second_order(x, d)(x).count_nonzero()

    class Explicit:
        def __call__(self, p):
            return torch.tanh(p)

        def A_jvp(self, p, v):
            return (1 - torch.tanh(p).square()) * v

    rule = Explicit()
    m = mr.SignalModel(rule)
    with pytest.raises(NotImplementedError, match="jvp explicitly"):
        m.second_order(x, d)
    result = m.second_order(x, d, jvp=rule.A_jvp)(x)
    u = x.tanh()
    expected = -2 * u * (1 - u.square()) * d * x
    torch.testing.assert_close(result, expected.mT.cfloat(), rtol=5e-5, atol=2e-6)
    with pytest.raises(ValueError, match="contrasts"):
        model.second_order(x, d, jvp=lambda p, v: v[..., :1])
    with pytest.raises(NotImplementedError, match="excludes"):
        mr.SignalModel(lambda p: p.abs()).second_order(x, d)
    with pytest.raises(ValueError, match="matching"):
        model.second_order(x, d[:2])
    with pytest.raises(TypeError, match="float32"):
        model.second_order(x, d.double())
    with pytest.raises(ValueError, match="detached"):
        model.second_order(x.requires_grad_(), d)


def test_replay_with_a_known_map_and_no_gradient_history():
    x = torch.linspace(0.1, 0.9, 24).reshape(3, 4, 2)
    d = x.flip(-1)
    gain = x[..., :1] + 1
    calls = []

    def signal(p):
        calls.append(None)
        return torch.exp(p) * gain

    model = mr.SignalModel(signal)
    with torch.no_grad():
        second = model.second_order(x, d)
        count = len(calls)
        for v in (x, x + d):
            expected = (gain * x.exp() * d * v).movedim(-1, 0)
            torch.testing.assert_close(second(v), expected.cfloat())
        assert len(calls) == count
    gain.requires_grad_()
    with pytest.raises(ValueError, match="detached"):
        model.second_order(x, d)


def test_reject_foreign_formula_pointer():
    x = torch.ones(3, 5, 4)
    op = mr.SignalModel(_signal).second_order(x, x)
    with pytest.raises(ValueError, match="share a device"):
        op.formula.product(x, torch.empty_like(x, device="meta"))
    with pytest.raises(ValueError, match="share a device"):
        op.formula.product(x.to("meta"), x.to("meta"))
