"""Implicit data derivatives against complex128 damped least squares."""

import mrlang as mr
import pytest
import torch
from test_least_squares import problem
from torch.autograd import forward_ad


@pytest.mark.parametrize("method", ["lsqr", "lsmr", "auto"])
@pytest.mark.parametrize("m,n", [(9, 4), (4, 9)])
def test_data_derivatives(method, m, n):
    a, op, b = problem(m, n)
    a = a.cdouble()
    matrix = torch.linalg.solve(a.mH @ a + 0.25 * torch.eye(n), a.mH)
    opts = dict(method=method, damp=0.5, implicit=True, check=1, tol=2e-6)
    b.requires_grad_()
    db = b.detach().flip(0).conj()
    with torch.no_grad(), forward_ad.dual_level():
        dual = forward_ad.make_dual(b, db)
        _, dx = forward_ad.unpack_dual(mr.least_squares(op, dual, **opts).x)
    x = mr.least_squares(op, b, **opts).x
    grad = torch.autograd.grad(x.abs().square().sum(), b, create_graph=True)[0]
    hv = torch.autograd.grad(grad, b, db)[0]
    for actual, ref in [
        (dx, matrix @ db.cdouble()),
        (grad, 2 * matrix.mH @ matrix @ b.cdouble()),
        (hv, 2 * matrix.mH @ matrix @ db.cdouble()),
    ]:
        torch.testing.assert_close(actual.cdouble(), ref, rtol=6e-5, atol=1e-5)


def test_refuse_truncation_and_mutation():
    a, op, b = problem()
    with pytest.raises(ValueError, match="positive damping"):
        mr.lsqr(op, b, implicit=True)
    with pytest.raises(RuntimeError, match="did not converge"):
        mr.lsmr(op, b, damp=0.5, implicit=True, iters=1)
    # Stationary data converge immediately but the adjoint problem does not.
    x = mr.lsqr(
        op, torch.zeros_like(b, requires_grad=True), damp=0.5, implicit=True, iters=1
    ).x
    with pytest.raises(RuntimeError, match="did not converge"):
        x.real.sum().backward()
    y = mr.lsmr(op, b.requires_grad_(), damp=0.5, implicit=True).x
    a.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        y.real.sum().backward()


def test_reverse_budget():
    _, op, b = problem()
    x = mr.lsqr(op, b.requires_grad_(), damp=0.5, implicit=True, max_state_bytes=272).x
    with pytest.raises(MemoryError):
        x.real.sum().backward()


@pytest.mark.parametrize("solve", [mr.lsqr, mr.lsmr])
def test_weighted_sense(solve):
    g = torch.Generator().manual_seed(411)
    maps = torch.randn(2, 4, 4, dtype=torch.complex64, generator=g)
    weights = torch.linspace(0, 1, 32).reshape(maps.shape)
    op = (
        mr.Diagonal(weights)
        @ mr.FFT(maps.shape, (1, 2), centred=False)
        @ mr.Coils(maps, (4, 4))
    )
    b = torch.randn(maps.shape, dtype=torch.complex64, generator=g, requires_grad=True)
    out = solve(op, b, damp=0.7, implicit=True, check=1, tol=3e-6)
    grad = torch.autograd.grad(out.x.abs().square().sum(), b)[0]
    basis = torch.eye(16, dtype=torch.complex128).view(16, 1, 4, 4)
    a = (
        (weights * torch.fft.fftn(basis * maps, dim=(-2, -1), norm="ortho"))
        .flatten(1)
        .T
    )
    j = torch.linalg.solve(a.mH @ a + 0.49 * torch.eye(16, dtype=a.dtype), a.mH)
    ref = 2 * j.mH @ (j @ b.cdouble().flatten())
    torch.testing.assert_close(grad.flatten().cdouble(), ref, rtol=6e-5, atol=1e-5)
