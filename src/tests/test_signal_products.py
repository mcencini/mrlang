"""One signal snapshot shared by inverse problems, training and uncertainty."""

import mrlang as mr
import pytest
import torch
from mrlang import _formula, _runtime
from test_signal_curvature import _rule, _signal


@pytest.fixture(autouse=True)
def native():
    if _formula.formula_library("cpu") is None or _runtime.cpu_lines() is None:
        pytest.skip("needs native CPU formulas and generated passes")


def pair(a, b):
    return (a.conj() * b).real.sum()


@pytest.mark.parametrize("manual,chunk", [(False, 1), (True, 3), (False, None)])
def test_composition(manual, chunk, monkeypatch):
    def forbidden(*args):
        pytest.fail("unexpected native dense linearization")

    monkeypatch.setattr(_formula.Formula, "matrix", forbidden)
    gen = torch.Generator().manual_seed(294)
    x = torch.rand(3, 3, 4, generator=gen)
    d, v = torch.randn(2, *x.shape, generator=gen)
    maps, dmaps = torch.randn(2, 2, 3, 3, generator=gen, dtype=torch.complex64)
    sampling = 0.1 + torch.rand(3, 3, generator=gen)
    target, probe = torch.randn(2, 2, 4, 3, 3, dtype=torch.complex64, generator=gen)
    std = 0.2 + torch.rand(1, 1, 4, generator=gen)
    ds = torch.randn(x.shape, generator=gen)
    noise = mr.uncertainty.Noisy(x.clone(), std)

    def acq(maps):
        return mr.Sense(maps, (4, 3, 3), mask=sampling, storage=torch.complex64)

    model = mr.SignalModel(_signal)
    plan = mr.signal_derivatives(
        model,
        x,
        d,
        encoding=acq(maps),
        dencoding=acq(dmaps),
        jvp=_rule if manual else None,
        contrasts=chunk,
    )
    assert plan.plan.contrasts_per_pass == (chunk or 4)
    assert plan.plan.jvp_rule == ("explicit" if manual else "automatic")
    assert plan.plan.encoding_weights and plan.plan.variation_weights
    assert plan.plan.encoding_retained_bytes >= maps.nbytes + dmaps.nbytes
    assert plan.plan.encoding_workspace_bytes >= 0
    assert all(w.rounding_norm == 0 for w in plan.plan.encoding_weights)
    point, delta = x.double(), d.double()
    m, dm = maps.cdouble(), dmaps.cdouble()
    x.zero_()
    d.zero_()
    maps.zero_()
    dmaps.zero_()
    # Direct centered Fourier matrix, independent of the compiled FFT.
    grid = torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2)).double()
    fourier = torch.exp(-2j * torch.pi * (grid @ grid.T) / 3) / 3

    def encoded(z, t):
        coil = (m + t * dm)[:, None] * _signal(z).movedim(-1, 0)[None]
        return sampling * (coil.flatten(2) @ fourier.T).view_as(coil)

    def evaluate(t):
        p = (point + t * delta).requires_grad_()
        y = encoded(p, t)
        loss = 0.5 * (y - target).abs().square().sum()
        grad = torch.autograd.grad(loss, p, retain_graph=True)[0]
        g = torch.autograd.grad(pair(probe, y), p)[0]
        variance = (g * (std.double() + t * ds.double())).square().sum()
        out, jv = torch.autograd.functional.jvp(lambda z: encoded(z, t), p, v.double())
        return out, jv, loss.detach(), grad, g, variance

    h = 1e-4
    expected = evaluate(0)
    changed = tuple(
        (u - w) / (2 * h) for u, w in zip(evaluate(h), evaluate(-h), strict=True)
    )
    loss, g, hvp = plan.loss(target)
    var, dvar = plan.variance(noise, probe, dstd=ds)
    actual = plan.signal(), plan.jvp(v), loss, g, plan.vjp(probe), var
    derivative = (
        plan.directional(),
        plan.mixed(v),
        pair(plan.signal() - target, plan.directional()),
        hvp,
        plan.mixed_vjp(probe),
        dvar,
    )
    for got, want in zip((*actual, *derivative), (*expected, *changed), strict=True):
        torch.testing.assert_close(got, want.to(got), atol=2e-5, rtol=7e-5)
    torch.testing.assert_close(
        pair(probe, plan.mixed(v)), pair(v, plan.mixed_vjp(probe)), atol=1e-5, rtol=1e-5
    )

    # A full Jacobian only in this test, to check a converged, preconditioned solve.
    def solve(t):
        j = torch.autograd.functional.jacobian(
            lambda z: torch.view_as_real(encoded(z, t)).flatten(), point + t * delta
        ).flatten(1)
        return torch.linalg.solve(
            j.T @ j + 4 * torch.eye(len(j.T)), v.double().flatten()
        ).view_as(v)

    z, dz = plan.normal_response(v, lam=4.0, precond=1 + point.float(), tol=2e-5)
    for got, want in [(z, solve(0)), (dz, (solve(h) - solve(-h)) / (2 * h))]:
        torch.testing.assert_close(got, want.float(), atol=2e-5, rtol=1e-4)
    with pytest.raises(RuntimeError, match="residual"):
        plan.normal_response(v, lam=1, iters=1)


def test_captured_maps_and_reuse():
    x = torch.arange(24).reshape(3, 4, 2).float() / 30
    d = x.flip(-1)
    gain = (x[..., :1] + 1).expand_as(x)
    calls = []

    def equation(p):
        calls.append(None)
        return torch.exp(p) * gain

    plan = mr.signal_derivatives(mr.SignalModel(equation), x, d, contrasts=1)
    count = len(calls)
    expected = (x.exp() * gain * d * x).movedim(-1, 0).cfloat()
    gain[..., 0].zero_()
    for _ in range(2):
        torch.testing.assert_close(plan.mixed(x), expected)
    assert len(calls) == count
    assert plan.plan.encoding_retained_bytes == plan.plan.encoding_workspace_bytes == 0
    z, dz = plan.normal_response(x, lam=1.0)
    assert z.shape == dz.shape == x.shape


def test_guards():
    class Special:
        def __call__(self, p):
            return p.exp()

        def A_jvp(self, p, d):
            return p.exp() * d

    x = torch.ones(3, 2)
    model = mr.SignalModel(Special())
    with pytest.raises(NotImplementedError, match="pass jvp explicitly"):
        mr.signal_derivatives(model, x, x)
    plan = mr.signal_derivatives(model, x, x, jvp=Special().A_jvp)
    with pytest.raises(ValueError, match="finite detached"):
        plan.jvp(x.double())
    with pytest.raises(ValueError, match="positive"):
        plan.normal_response(x, lam=1.0, precond=x * 0)
    with pytest.raises(ValueError, match="encoding"):
        mr.signal_derivatives(model, x, x, encoding=mr.Diagonal(x), jvp=Special().A_jvp)
    with pytest.raises(ValueError, match="zero standard"):
        plan.variance(mr.uncertainty.Noisy(x, 0), plan.signal(), dstd=x)
    with pytest.raises(NotImplementedError, match="excludes"):
        mr.signal_derivatives(mr.SignalModel(lambda p: p.abs()), x, x)


def test_prescribed_events_and_discrete_steps():
    # A pulse rotates longitudinal magnetization, transverse signal is
    # read, then spoiling and one Euler recovery step precede the next RF.
    def train(p):
        rho, r, alpha, dt = (p[..., i : i + 1] for i in range(4))
        z = rho
        echoes = []
        for _ in range(4):
            echoes.append(z * torch.sin(alpha))
            z = z * torch.cos(alpha)
            z = z + dt * r * (rho - z)
        return torch.cat(echoes, -1)

    x = torch.tensor([[0.8, 1.3, 1.1, 0.23], [1.0, 1.1, 0.9, 0.29]])
    direction = torch.zeros_like(x)
    direction[:, 3] = 1.0
    tissue = torch.zeros_like(x)
    tissue[:, 1] = 1.0
    plan = mr.signal_derivatives(mr.SignalModel(train), x, direction, contrasts=2)

    def closed(r, t, continuous):
        rho, rate, alpha, dt = x.double().T
        u = (rate + r) * (dt + t)
        a = torch.exp(-u) if continuous else 1 - u
        c = a * alpha.cos()
        z = (1 - a) / (1 - c)
        return torch.stack([rho * alpha.sin() * (z + (1 - z) * c**i) for i in range(4)])

    def difference(continuous):
        h = 2.0e-4

        def value(r, t):
            return closed(r * h, t * h, continuous)

        return (value(1, 1) - value(1, -1) - value(-1, 1) + value(-1, -1)) / (4 * h * h)

    got = plan.mixed(tissue)
    torch.testing.assert_close(got, difference(False).cfloat(), rtol=3e-5, atol=2e-6)
    assert (got.real - difference(True)).norm() > 0.1


def test_expanded_input_binding_and_refusals():
    x = torch.linspace(0.1, 0.8, 8).reshape(4, 2)
    d = torch.ones_like(x)
    model = mr.SignalModel(lambda p: p.square())
    w = torch.eye(2)[:, :, None].expand(2, 2, 4)
    op = mr.Mix(w, (2, 4))
    op.weights[0, 0, 1] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        mr.signal_derivatives(model, x, d, encoding=op)
    with pytest.raises(ValueError, match="contrasts"):
        mr.signal_derivatives(model, x, d, contrasts=False)
    plan = mr.signal_derivatives(model, x, d)
    with pytest.raises(ValueError, match="independent"):
        plan.variance(
            mr.uncertainty.Noisy(x, coils=torch.eye(2), axis=1), plan.signal()
        )
    with pytest.raises(ValueError, match="finite detached"):
        plan.mixed_vjp(torch.full((2, 4), float("nan"), dtype=torch.complex64))
