"""Finite and stationary time/coil sensitivities for the same noisy CPU fit."""

import mrlang as mr
import torch


def _problem():
    axis = torch.arange(-1, 2, dtype=torch.float64)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    maps = torch.stack((0.7 + 0.1j * x, (0.6 - 0.1 * y) * torch.exp(0.2j * x))).cfloat()
    t = torch.tensor([0.004, 0.011, 0.024, 0.043])
    prior = torch.stack((0.55 + 0.03 * x, 0.8 - 0.08j * y)).cfloat()
    truth = (0.9 + 0.1j * x) * torch.exp(
        -25 * t.double()[:, None, None] * (0.65 + 0.1 * y)
    )
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / 3)
    dft = torch.kron(f, f) / 3
    k = (truth[:, None] * maps.cdouble()).flatten(-2) @ dft.T
    noise = torch.randn(
        k.shape, dtype=k.dtype, generator=torch.Generator().manual_seed(294)
    )
    return t, maps, prior, (k + 0.02 * noise).view(4, 2, 3, 3).cfloat(), dft


def _reference(t, maps, prior, data, dft, lam, finite):
    # Full sampling lets us eliminate complex water at each real rate.
    power = maps.abs().square().sum(0)
    z = (data.flatten(-2) @ dft.conj()).view_as(data)
    back = (maps.conj() * z).sum(1)
    rate = prior[0].real
    s = -25 * t[:, None, None]
    if finite:
        # Project the first step onto span(b, Ab, A²b, A³b), in real coordinates.
        w = prior[1]
        e = torch.exp(s * rate)
        slope = s * e * w

        def pull(z):
            return torch.stack(((slope.conj() * z).real.sum(0), (e * z).sum(0)))

        def normal(x):
            return pull(power * (slope * x[0].real + e * x[1])) + lam * x

        def columns(xs):
            return torch.stack([torch.view_as_real(x).flatten() for x in xs], dim=1)

        basis = [pull(back - power * e * w)]
        for _ in range(4):
            basis.append(normal(basis[-1]))
        v, av = columns(basis[:-1]), columns(basis[1:])
        c = torch.linalg.solve(v.T @ av, v.T @ v[:, 0])
        assert (av @ c - v[:, 0]).norm() > 1e-6 * v[:, 0].norm()
        return (
            rate + torch.view_as_complex((v @ c).reshape(*prior.shape, 2))[0].real
        ).mean()

    for _ in range(8):
        e = torch.exp(s * rate)
        norm = (power * e.square()).sum(0) + lam
        w = ((e * back).sum(0) + lam * prior[1]) / norm
        r = power * e * w - back
        dr = s * e * w
        g = (dr.conj() * r).real.sum(0) + lam * (rate - prior[0].real)
        # Eliminate water from the full Hessian, retaining residual curvature.
        coupling = (s * e * r + power * e * dr).sum(0)
        h = (s * dr.conj() * r + power * dr.abs().square()).real.sum(0)
        rate = rate - g / (h + lam - coupling.abs().square() / norm)
    assert g.abs().max() < 1e-12
    return rate.mean()


def test_mixed_echo_time_and_maps():
    t, maps, prior, data, dft = _problem()
    lam = 1.5
    dt = torch.tensor([0.003, -0.005, 0.009, 0.015])
    dm = maps * torch.tensor([0.2 + 0.1j, -0.05 + 0.1j])[:, None, None]

    def ref(a, b, finite):
        return _reference(
            t.double() + a * dt.double(),
            maps.cdouble() + b * dm.cdouble(),
            prior.cdouble(),
            data.cdouble(),
            dft,
            lam,
            finite,
        )

    # Move the times and the maps independently, holding the data fixed.
    def difference(h, finite):
        return (
            ref(h, h, finite)
            - ref(h, -h, finite)
            - ref(-h, h, finite)
            + ref(-h, -h, finite)
        ) / (4 * h * h)

    def target(finite):
        fd = [difference(h, finite) for h in (0.2, 0.1, 0.05, 0.025)]
        # Second-order central differences should approach a stable value.
        changes = torch.diff(torch.stack(fd)).abs()
        assert torch.all(changes[1:] < 0.3 * changes[:-1])
        return ref(0, 0, finite), (4 * fd[-1] - fd[-2]) / 3

    def products(steps, implicit):
        a, b = torch.zeros(2, requires_grad=True).unbind()
        model = mr.MultiEcho(t + a * dt, (3, 3), field=False, scale={"R2": 25.0})
        op = mr.Sense(maps + b * dm)
        with torch.set_grad_enabled(not implicit):
            fit = mr.gauss_newton_steps(
                model, data, prior, iters=steps, cg_iters=4, lam=lam, encoding=op
            )
        if implicit:
            fit = mr.implicit_echo_fit(
                model, data, prior, solution=fit, lam=lam, encoding=op
            )
        with torch.no_grad():
            misfit = op(model(fit.detach())) - data
            assert misfit.norm() > 0.01 * data.norm()
        loss = fit[0].real.mean()
        da, db = torch.autograd.grad(loss, (a, b), create_graph=True)
        ab = torch.autograd.grad(da, b, retain_graph=True)[0]
        ba = torch.autograd.grad(db, a)[0]
        return torch.stack((loss, ab, ba)).detach().double()

    early = products(1, False)
    late = products(6, False)
    stationary = products(6, True)
    one, root = target(True), target(False)
    # The first update's cross term even has the opposite sign. Treating
    # every finite step as a stationary solve would fail this comparison.
    assert early[1] < 0 < stationary[1]
    for actual, (value, mixed) in ((early, one), (late, root), (stationary, root)):
        torch.testing.assert_close(actual[0], value, rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(actual[1:], mixed.expand(2), rtol=1e-4, atol=1e-9)
        torch.testing.assert_close(actual[1], actual[2], rtol=2e-5, atol=1e-9)
