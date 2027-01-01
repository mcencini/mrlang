"""Checked implicit derivatives against scalar variable projection."""

import pytest
import torch

import mrlang as mr


def _reference(x0, y, t, lam):
    # Eliminate water analytically. Each voxel then has just one real
    # unknown. Newton on the reduced objective uses analytic derivatives.
    initial, water = x0
    s = -25 * t[:, None, None]

    def amplitudes(rate):
        e = torch.exp(s * rate)
        norm = e.square().sum(0) + lam
        w = ((e * y).sum(0) + lam * water) / norm
        return w, e, norm

    rate = initial.real
    for _ in range(8):
        w, e, norm = amplitudes(rate)
        de = s * e
        dw = (de * (y - 2 * e * w)).sum(0) / norm
        r = e * w - y
        slope = (de * w.conj() * r).real.sum(0) + lam * (rate - initial.real)
        curvature = lam + (
            de * ((s * w + dw).conj() * r + w.conj() * (de * w + e * dw))
        ).real.sum(0)
        rate = rate - slope / curvature
    assert slope.abs().max() < 1e-12
    return torch.stack((rate + 1j * initial.imag, amplitudes(rate)[0]))


def _problem():
    gen = torch.Generator().manual_seed(294)
    t = torch.tensor([0.005, 0.014, 0.028])
    x0 = torch.randn(2, 2, 2, dtype=torch.complex64, generator=gen)
    x0[0] = 0.5 + 0.1 * x0[0].real
    y = torch.randn(3, 2, 2, dtype=x0.dtype, generator=gen)
    lam = torch.tensor(1.5)
    args = x0, y, t, lam
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)
    directions[2].mul_(0.005)

    return args, directions


def test_echo_solution_curvature(derivative_device):
    args, directions = _problem()

    def products(fit, inputs):
        for a in inputs:
            a.requires_grad_()
        z = fit(*inputs)
        loss = torch.view_as_real(z - 0.25).square().mean()
        g = torch.autograd.grad(loss, inputs, create_graph=True)
        hv = torch.autograd.grad(
            g, inputs, tuple(d.to(a) for d, a in zip(directions, inputs, strict=True))
        )
        return (z, *g, *hv)

    def fit(x0, y, t, lam):
        model = mr.MultiEcho(
            t,
            (2, 2),
            field=False,
            basis=torch.eye(3, dtype=torch.complex64, device=t.device),
            scale={"R2": 25.0},
        )
        with torch.no_grad():
            candidate = mr.gauss_newton(
                model, y, x0, iters=20, cg_iters=6, damping=0, lam=lam
            )
            assert (model(candidate) - y).norm() > 0.1 * y.norm()
        z = mr.implicit_echo_fit(model, y, x0, lam=lam, solution=candidate)
        assert torch.equal(z, candidate)
        return z

    expected = products(
        _reference, tuple(a.cdouble() if a.is_complex() else a.double() for a in args)
    )
    actual = products(fit, tuple(a.to(derivative_device) for a in args))
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=2e-5)


def test_one_bad_voxel_refuses_fit(derivative_device):
    model = mr.MultiEcho(
        torch.tensor([0.01, 0.02], device=derivative_device),
        (3, 2),
        field=False,
        scale={"R2": 25},
    )
    x0 = model.initial()
    y = model(x0)

    def check(lam=1.0, **kwargs):
        return mr.implicit_echo_fit(model, y, x0, lam=lam, solution=x0, **kwargs)

    assert torch.equal(check(), x0)
    with pytest.raises(ArithmeticError, match="ill-conditioned"):
        check(lam=1e-6)
    y[:, 1, 0] = 0.1
    with pytest.raises(ArithmeticError, match="stationarity"):
        check()
    # Zero gradient, but a large residual changes the mixed rate/water
    # block and makes the full Hessian indefinite. J*J + I stays SPD.
    y[:, 1, 0] = torch.tensor([100.0, -100.0])
    with pytest.raises(ArithmeticError, match="positive definite"):
        check()
    y[:, 1, 0] = torch.nan
    with pytest.raises(ArithmeticError, match="nonfinite"):
        check()
    with pytest.raises(ValueError, match="tol"):
        check(tol=float("inf"))
    with pytest.raises(ValueError, match="max_condition"):
        check(max_condition=0)
    with pytest.raises(ValueError, match="detached"):
        mr.implicit_echo_fit(model, y, x0, lam=1, solution=x0.clone().requires_grad_())


def test_inversion_prior_sensitivity():
    times, ti = torch.tensor([0.005, 0.014]), torch.tensor([0.2, 0.7])
    model = mr.InversionMultiEcho(ti, times, (1,), scale={"R2": 25.0, "field": 12.0})
    fit = model.initial(R2=15, field=4, R1s=1.1, Mss=0.8 + 0.1j, M0=1 - 0.1j)
    y = model(fit)
    prior = fit.clone().requires_grad_()
    z = mr.implicit_echo_fit(model, y, prior, solution=fit, lam=0.4)
    probe = torch.arange(5, dtype=torch.float32)[:, None] + 0.5j
    (got,) = torch.autograd.grad(z, prior, probe)

    def signal(v):
        field, r2, r1, steady, initial = torch.view_as_complex(v.view(5, 2))
        water = steady - (steady + initial) * torch.exp(-ti.double()[:, None] * r1.real)
        s = water * torch.exp(
            times.double() * (2j * torch.pi * 12 * field.real - 25 * r2.real)
        )
        return torch.view_as_real(s).flatten()

    # With zero residual, the exact Hessian reduces to J^T J + lam I.
    j = torch.autograd.functional.jacobian(
        signal, torch.view_as_real(fit).double().flatten()
    )
    want = torch.linalg.solve(
        j.T @ j + 0.4 * torch.eye(10, dtype=j.dtype),
        0.4 * torch.view_as_real(probe).double().flatten(),
    )
    torch.testing.assert_close(
        torch.view_as_real(got).flatten(), want.float(), rtol=5e-5, atol=2e-6
    )
    # The prior derivative is self-adjoint at this point. Only one
    # input carries a tangent. All the others must contribute zero.
    fw = torch.autograd.forward_ad
    with torch.no_grad(), fw.dual_level():
        dual = fw.make_dual(fit, probe)
        result = mr.implicit_echo_fit(model, y, dual, solution=fit, lam=0.4)
        torch.testing.assert_close(
            fw.unpack_dual(result).tangent, got, rtol=5e-5, atol=2e-6
        )
        with pytest.raises(ValueError, match="detached"):
            mr.implicit_echo_fit(model, y, fit, solution=dual, lam=0.4)
    with pytest.raises(NotImplementedError, match="torch.func"):
        torch.func.jvp(
            lambda p: mr.implicit_echo_fit(model, y, p, solution=fit, lam=0.4),
            (fit,),
            (probe,),
        )


@pytest.mark.parametrize("record", [False, True])
def test_dual_echo_fit(record):
    args, directions = _problem()

    double = tuple(
        (a.cdouble() if a.is_complex() else a.double()).requires_grad_() for a in args
    )
    shifts = tuple(d.to(a) for d, a in zip(directions, double, strict=True))
    point, dz = torch.autograd.functional.jvp(
        _reference, double, shifts, create_graph=True
    )
    loss = torch.view_as_real(point - 0.25).square().mean()
    g = torch.autograd.grad(loss, double, create_graph=True)
    want = torch.autograd.grad(g, double, shifts)

    fit = point.detach().cfloat()
    for a in args:
        a.requires_grad_(record)
    fw = torch.autograd.forward_ad
    with torch.set_grad_enabled(record), fw.dual_level():
        x, y, t, lam = tuple(
            fw.make_dual(a, d) for a, d in zip(args, directions, strict=True)
        )
        model = mr.MultiEcho(t, (2, 2), field=False, scale={"R2": 25.0})
        z = mr.implicit_echo_fit(model, y, x, lam=lam, solution=fit)
        value, tangent = fw.unpack_dual(z)
        assert torch.equal(value, fit)
        torch.testing.assert_close(tangent, dz.cfloat(), rtol=5e-5, atol=2e-6)
        if record:
            loss = torch.view_as_real(z - 0.25).square().mean()
            forward_first = torch.autograd.grad(
                fw.unpack_dual(loss).tangent, args, retain_graph=True
            )
            reverse_first = tuple(
                fw.unpack_dual(a).tangent
                for a in torch.autograd.grad(loss, (x, y, t, lam))
            )
            for result in (forward_first, reverse_first):
                for got, ref in zip(result, want, strict=True):
                    torch.testing.assert_close(got, ref.to(got), rtol=5e-4, atol=2e-5)
        else:
            assert not tangent.requires_grad
