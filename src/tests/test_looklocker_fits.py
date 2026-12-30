"""Finite and stationary Look-Locker derivatives in six real coordinates."""

import math

import mrlang as mr
import pytest
import torch


def _model(physical, t, basis, **kwargs):
    if physical:
        return mr.LookLockerT1(
            t, (1,), tr=0.1, flip=0.2, scale=0.7, basis=basis, **kwargs
        )
    return mr.LookLocker(t, (1,), basis=basis, **kwargs)


def _pack(z):
    return torch.view_as_real(z.resolve_conj()).flatten()


def _unpack(z):
    return torch.view_as_complex(z.reshape(-1, 1, 2).contiguous())


def _signal(physical, v, t, basis):
    a, b, m = _unpack(v).flatten()
    if physical:
        r = b.real - math.log(math.cos(0.2)) / 0.1 + 0.7 * a.real
        q = b.real * r / (r.square() + 1e-8)
        out = m * (q - (1 + q) * torch.exp(-t * r))
    else:
        out = b - (b + m) * torch.exp(-t * a.real)
    return _pack(basis.cdouble() @ out)


def _problem(physical):
    x = torch.tensor([0.6 + 0.1j, 1.2 - 0.25j, 0.7 + 0.4j], dtype=torch.complex128)
    t = torch.tensor([0.1, 0.3, 0.7, 1.3], dtype=torch.float64)
    basis = torch.tensor(
        [[1.0, 0.2, 0.0, 0.0], [0.0, 0.0, 1.0, -0.1], [0.0, 0.7, 0.0, 0.3]],
        dtype=t.dtype,
    )
    lam = torch.tensor(1.7, dtype=t.dtype)
    v = _pack(x)

    def f(z):
        return _signal(physical, z, t, basis)

    residual = torch.linspace(-0.15, 0.1, 6, dtype=t.dtype)
    y = f(v) - residual
    # Make the chosen point exactly stationary with a nonzero data residual.
    start = v + torch.func.jacrev(f)(v).T @ residual / lam
    return v, (_unpack(y), _unpack(start), t, basis, lam)


def _reference(physical, candidate, implicit, y, x0, t, basis, lam):
    start = _pack(x0)

    def f(z):
        return _signal(physical, z, t, basis)

    if not implicit:
        # First CG projection of the first Gauss-Newton step.
        j = torch.func.jacrev(f)(start)
        rhs = j.T @ (_pack(y) - f(start))
        alpha = (rhs @ rhs) / ((j @ rhs).square().sum() + lam * (rhs @ rhs))
        return _unpack(start + alpha * rhs)

    def loss(z):
        return ((f(z) - _pack(y)).square().sum() + lam * (z - start).square().sum()) / 2

    grad = torch.func.grad(loss)
    assert grad(candidate).norm() < 1e-12
    # At a root two exact Newton steps from a constant point recover
    # solution derivatives through order two by quadratic convergence.
    z = candidate
    for _ in range(2):
        z = z - torch.linalg.solve(torch.func.jacrev(grad)(z), grad(z))
    return _unpack(z)


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("implicit", [False, True])
def test_products(physical, implicit):
    point, args = _problem(physical)
    solution = _unpack(point).cfloat()

    def fit(y, x0, t, basis, lam):
        m = _model(physical, t, basis)
        if implicit:
            return mr.implicit_echo_fit(m, y, x0, solution=solution, lam=lam)
        return mr.gauss_newton_steps(m, y, x0, iters=1, cg_iters=1, lam=lam)

    g = torch.Generator().manual_seed(294)
    dirs = tuple(torch.randn(a.shape, generator=g, dtype=a.dtype) for a in args)

    def products(fn, params):
        values = tuple(a.detach().requires_grad_() for a in params)
        d = tuple(w.to(a) for w, a in zip(dirs, values, strict=True))
        x = fn(*values)
        grad = torch.autograd.grad(
            _pack(x - 0.3).square().sum(), values, create_graph=True
        )
        hv = torch.autograd.grad(grad, values, d)
        return (x, *grad, *hv)

    fp32 = tuple(a.cfloat() if a.is_complex() else a.float() for a in args)

    def ref(*p):
        return _reference(physical, point, implicit, *p)

    for got, want in zip(products(fit, fp32), products(ref, args), strict=True):
        torch.testing.assert_close(got, want.to(got), atol=2e-5, rtol=3e-4)

    _, want = torch.autograd.functional.jvp(ref, args, dirs)
    direction = tuple(d.to(a) for a, d in zip(fp32, dirs, strict=True))
    if not implicit:
        _, got = torch.func.jvp(fit, fp32, direction)
        torch.testing.assert_close(got, want.to(got), atol=2e-5, rtol=3e-4)
    fw = torch.autograd.forward_ad
    with torch.no_grad(), fw.dual_level():
        inputs = [fw.make_dual(a, d) for a, d in zip(fp32, direction, strict=True)]
        got = fw.unpack_dual(fit(*inputs)).tangent
        torch.testing.assert_close(got, want.to(got), atol=2e-5, rtol=3e-4)


def test_refusals():
    point, args = _problem(False)
    y, x0, t, basis, lam = (a.cfloat() if a.is_complex() else a.float() for a in args)
    m = _model(False, t, basis)
    with pytest.raises(ArithmeticError, match="stationarity"):
        mr.implicit_echo_fit(m, y, x0, solution=x0, lam=lam)
    m = _model(False, t, basis, interpolate=0.001)
    with pytest.raises(NotImplementedError, match="interpolation"):
        mr.implicit_echo_fit(m, y, x0, solution=_unpack(point).cfloat(), lam=lam)
    with pytest.raises(TypeError, match="basis"):
        mr.gauss_newton_steps(
            _model(False, t, basis.cfloat()), y, x0, iters=1, cg_iters=1, lam=lam
        )


@pytest.mark.parametrize("physical", [False, True])
def test_stationary_candidate_from_finite_fit(physical):
    times = torch.tensor([0.08, 0.3, 0.7, 1.3], requires_grad=True)
    kwargs = dict(tr=0.1, flip=0.2) if physical else {}
    model = (mr.LookLockerT1 if physical else mr.LookLocker)(times, (2,), **kwargs)
    x0 = torch.tensor([[0.8, 1.0], [1.0, 1.1], [1.2, 0.9]], dtype=torch.complex64)
    with torch.no_grad():
        y = model(x0) + 0.03j
        fit = mr.gauss_newton_steps(model, y, x0, iters=3, cg_iters=3, lam=2.0)
        assert (model(fit) - y).norm() > 0.01
    x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=2.0)
    assert torch.equal(x, fit)
    (dt,) = torch.autograd.grad(x[0].real.sum(), times)
    assert torch.isfinite(dt).all() and dt.norm() > 0
