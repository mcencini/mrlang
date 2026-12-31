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
    with pytest.raises(ValueError, match="bound point"):
        plan.variance(mr.uncertainty.Noisy(x + 1), plan.signal())
    with pytest.raises(ValueError, match="finite detached"):
        plan.mixed_vjp(torch.full((2, 4), float("nan"), dtype=torch.complex64))


def test_readout_rules_and_sharing():
    rng = torch.Generator().manual_seed(295)
    x, d, v = 0.3 * torch.randn(3, 4, 3, generator=rng)
    weights, dw, scale, probe = torch.randn(
        4, 3, 4, generator=rng, dtype=torch.complex64
    )
    shape = probe.shape
    calls = []

    def opaque(z):
        calls.append(None)
        return z.detach().square()

    manual = mr.TorchFunction(
        opaque,
        shape,
        shape,
        jvp=lambda z, v: 2 * z * v,
        vjp=lambda z, y: 2 * z.conj() * y,
    )
    manual_pair = (lambda z, d, v: 2 * d * v, lambda z, d, y: 2 * d.conj() * y)

    def smooth(z):
        # Mix voxels and contrasts, with real-linear complex derivatives.
        return z + 0.1j * z.roll(1, 1).conj() * z.roll(1, 0)

    auto = mr.TorchFunction(smooth, shape, shape)
    readout = auto @ mr.Diagonal(scale) @ manual + (0.25 + 0.5j) * manual
    model = mr.SignalModel(lambda p: p.exp())
    plan = mr.signal_derivatives(
        model,
        x,
        d,
        encoding=mr.Diagonal(weights),
        dencoding=mr.Diagonal(dw),
        readout=readout,
        mixed_rules={manual: manual_pair},
        contrasts=1,
    )
    assert len(calls) == 1
    assert [kind for _, kind in plan.plan.readout] == [
        "explicit",
        "generated",
        "torch.func",
        "exact",
    ]
    assert plan.plan.readout_retained_bytes >= scale.nbytes
    assert plan.plan.readout_weights[0][0].rounding_norm == 0
    assert plan.plan.readout_workspace_bytes >= 0
    ref_scale = scale.cdouble()
    scale.zero_()
    psi = torch.tensor([[2.0, 0.3, -0.1], [0.3, 1.0, 0.25], [-0.1, 0.25, 1.3]])
    std = 1 + x.square()
    noise = mr.uncertainty.Noisy(x, std, coils=psi, axis=1)
    b = v.double()

    def reference(t):
        p = x.double() + t * d.double()

        def out(z):
            q = (z.exp().T * (weights.cdouble() + t * dw.cdouble())).square()
            return smooth(ref_scale * q) + (0.25 + 0.5j) * q

        def dense(z):
            return torch.view_as_real(out(z)).flatten()

        jac = torch.autograd.functional.jacobian(dense, p).flatten(1)
        fit = torch.linalg.solve(
            jac.T @ jac + 3 * torch.eye(p.numel()), b.flatten()
        ).view_as(p)
        y = out(p)
        jv = torch.view_as_complex((jac @ b.flatten()).reshape(*shape, 2))
        jt = (jac.T @ torch.view_as_real(probe.cdouble()).flatten()).view_as(p)
        g = (jac.T @ torch.view_as_real(y - probe).flatten()).view_as(p)
        scaled = jt * (std.double() + t * d.double())
        var = ((scaled @ psi.double()) * scaled).sum()
        return y, jv, jt, g, var, fit

    h = 1e-5
    value = reference(0)
    change = [
        (u - w) / (2 * h) for u, w in zip(reference(h), reference(-h), strict=True)
    ]
    _, g, hvp = plan.loss(probe)
    var, dvar = plan.variance(noise, probe, dstd=d)
    z, dz = plan.normal_response(v, lam=3.0, tol=3e-5)
    plan.signal().zero_()
    plan.directional().zero_()
    got = plan.signal(), plan.jvp(v), plan.vjp(probe), g, var, z
    delta = plan.directional(), plan.mixed(v), plan.mixed_vjp(probe), hvp, dvar, dz
    for actual, expected in zip((*got, *delta), (*value, *change), strict=True):
        torch.testing.assert_close(actual, expected.to(actual), rtol=3e-4, atol=5e-5)
    assert len(calls) == 1


def test_readout_refusals():
    x = torch.ones(3, 2)
    model = mr.SignalModel(lambda p: p.square())
    shape = (2, 3)

    def bind(op, **kwargs):
        return mr.signal_derivatives(model, x, x, readout=op, **kwargs)

    opaque = mr.TorchFunction(
        lambda y: y.detach(), shape, shape, lambda y, v: v, lambda y, q: q
    )
    with pytest.raises(NotImplementedError, match="rule pair"):
        bind(opaque)
    with pytest.raises(NotImplementedError, match="rule pair"):
        bind(opaque, mixed_rules={opaque: (lambda x, d, v: v, None)})
    auto = mr.TorchFunction(lambda y: y.square(), shape, shape)
    with pytest.raises(ValueError, match="unused"):
        bind(auto, mixed_rules={opaque: ()})
    with pytest.raises(ValueError, match="shape"):
        bind(mr.TorchFunction(lambda y: y.real, shape, shape))
    with pytest.raises(ValueError, match="shape"):
        bind(mr.TorchFunction(lambda y: y, x.shape, x.shape))
    with pytest.raises(RuntimeError, match="independent"):
        bind(mr.TorchFunction(lambda y: y.detach(), shape, shape))
    with pytest.raises(NotImplementedError, match="no mixed"):
        bind(model)
    with torch.inference_mode(), pytest.raises(ValueError, match="inference mode"):
        bind(auto)


@pytest.mark.parametrize("midpoint", [False, True])
def test_moving_event_with_fixed_topology(midpoint):
    # The number of steps and the order of the pre/post observations stay
    # fixed. The event, all step lengths and each stage time move with tau.
    def train(p):
        z, r, a, b, tau, gain = (p[..., i : i + 1] for i in range(6))

        def segment(z, t, h, u, n):
            for _ in range(n):
                slope = u + t - r * z
                if midpoint:
                    slope = u + (t + h / 2) - r * (z + h * slope / 2)
                z = z + h * slope
                t = t + h
            return z

        before = segment(z, tau * 0, tau / 2, a, 2)
        after = (gain * before).sin() + gain * tau
        end = segment(after, tau, (1 - tau) / 3, b, 3)
        return torch.cat((before, after, end), -1)

    x = torch.tensor([[0.3, 1.7, -0.3, 0.5, 0.4, 0.7], [0.6, 2.0, 0.4, -0.7, 0.3, 1.2]])
    d = torch.zeros_like(x)
    d[:, 4] = 1
    v = torch.tensor([0.1, 0.4, 0.3, -0.2, 0.0, 0.5]).expand_as(x)
    plan = mr.signal_derivatives(mr.SignalModel(train), x, d, contrasts=2)

    # Equivalent affine ODE in augmented coordinates (z, t, 1). The
    # discrete propagator is a polynomial in its generator, per segment.
    def reference(p, method=midpoint):
        z, r, a, b, tau, gain = p.T

        def segment(z, t, length, u, n):
            m = p.new_zeros(len(p), 3, 3)
            m[:, 0, 0], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2] = -r, 1.0, u, 1.0
            h = m * length[:, None, None] / n
            step = torch.eye(3) + h
            if method:
                step = step + (h @ h) / 2
            start = torch.stack([z, t, torch.ones_like(t)], -1)
            return (torch.linalg.matrix_power(step, n) @ start[..., None])[:, 0, 0]

        before = segment(z, torch.zeros_like(tau), tau, a, 2)
        after = (gain * before).sin() + gain * tau
        end = segment(after, tau, 1 - tau, b, 3)
        return torch.stack([before, after, end])

    point = x.double()
    h = 2.0e-4

    def products(sign):
        p = (point + sign * h * d.double()).requires_grad_()
        y, jv = torch.autograd.functional.jvp(reference, p, v.double())
        g = torch.autograd.grad(reference(p).sum(), p)[0]
        return y, jv, g

    values, tangent, cotangent = products(0)
    actual = plan.signal(), plan.jvp(v), plan.vjp(torch.ones_like(plan.signal()))
    for got, want in zip(actual, (values, tangent, cotangent), strict=True):
        torch.testing.assert_close(got, want.to(got), atol=2e-6, rtol=3e-5)
    delta = (
        plan.directional(),
        plan.mixed(v),
        plan.mixed_vjp(torch.ones_like(plan.signal())),
    )
    for got, plus, minus in zip(delta, products(1), products(-1), strict=True):
        torch.testing.assert_close(
            got, ((plus - minus) / (2 * h)).to(got), atol=2e-6, rtol=3e-5
        )
    assert (plan.signal().real - reference(point, not midpoint)).norm() > 0.02


def test_training_predictor():
    gen = torch.Generator().manual_seed(283)
    a, da = torch.randn(2, 3, 2, generator=gen)
    b, db = torch.randn(2, 2, generator=gen)
    features = torch.randn(4, 3, generator=gen)
    target = torch.randn(2, 4, generator=gen, dtype=torch.complex64)

    def predict(w, bias):
        return torch.sigmoid(features @ w + bias)

    x, d = torch.func.jvp(predict, (a, b), (da, db))
    model = mr.SignalModel(lambda p: (-p).exp())
    op = mr.TorchFunction(lambda y: y * y.conj(), target.shape, target.shape)
    plan = mr.signal_derivatives(model, x, d, readout=op)
    loss, grad, delta = plan.training_loss(target, predict, (a, b), (da, db))

    w, bias = a.double().requires_grad_(), b.double().requires_grad_()
    signal = (-2 * torch.sigmoid(features.double() @ w + bias)).exp().T
    want = (signal - target).abs().square().sum() / 2
    g = torch.autograd.grad(want, (w, bias), create_graph=True)
    dg = torch.autograd.grad(pair(g[0], da) + pair(g[1], db), (w, bias))
    for got, expect in zip((loss, *grad, *delta), (want, *g, *dg), strict=True):
        torch.testing.assert_close(got, expect.to(got), rtol=1e-5, atol=2e-6)
    with pytest.raises(ValueError, match="bound point and direction"):
        plan.training_loss(target, predict, (a, b), (da, -db))
    with pytest.raises(ValueError, match="matching"):
        plan.training_loss(target, predict, (a, b), (da,))
    with torch.inference_mode(), pytest.raises(ValueError, match="inference mode"):
        plan.vjp(target)
