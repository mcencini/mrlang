"""Matrix-free shifted solves against the derivatives of a dense system."""

import mrlang as mr
import pytest
import torch
from test_algebra import cplx


def system(weights, kind, dense):
    shape = (4, 4)
    if kind == "sum":
        if dense:
            return torch.diag((weights.expand(shape) + 0.1).flatten())
        return mr.Diagonal(weights, shape) + 0.1 * mr.Identity(shape)
    if kind == "shared":
        if dense:
            return torch.diag(weights.abs().square().flatten())
        return mr.Diagonal(weights).N
    mask = torch.eye(4) == 0
    if dense:
        eye = torch.eye(16, dtype=weights.dtype).view(16, *shape)
        a = weights * eye[:, None]
        k = torch.fft.fft2(torch.fft.ifftshift(a, dim=(-2, -1)), norm="ortho")
        samples = torch.fft.fftshift(k, dim=(-2, -1)) * mask
        A = samples.reshape(16, -1).T
        return A.H @ A
    return mr.Sense(weights, mask=mask).N


@pytest.mark.parametrize("kind", ["sum", "shared", "maps"])
@pytest.mark.parametrize("linear", [True, False])
def test_mixed_weight_curvature(kind, linear):
    w = cplx(3, 4, 4, seed=4)
    if kind == "sum":
        w = w[0, :1].abs()
    elif kind == "shared":
        w = w[0]
    b = cplx(4, 4, seed=9)
    c = cplx(4, 4, seed=7)
    dw = cplx(*w.shape, seed=5)
    directions = (
        dw if w.is_complex() else dw.real,
        cplx(4, 4, seed=2),
        torch.tensor(0.2),
    )

    def products(weights, rhs, lam, dense):
        args = weights, rhs, lam
        for t in args:
            t.requires_grad_()
        normal = system(weights, kind, dense)
        if dense:
            K = normal + lam * torch.eye(16, dtype=normal.dtype)
            x = torch.linalg.solve(K.to(rhs.dtype), rhs.flatten()).reshape_as(rhs)
        else:
            x = mr.cg(normal, rhs, lam=lam, iters=80, tol=1e-7, check=1)
        loss = (c.conj() * x).sum().real
        if not linear:
            loss = loss + x.abs().square().sum()
        grads = torch.autograd.grad(loss, args, create_graph=True)
        along = sum(
            (g.conj() * d).sum().real for g, d in zip(grads, directions, strict=True)
        )
        return x, *grads, *torch.autograd.grad(along, args)

    want = products(
        w.cdouble() if w.is_complex() else w.double(),
        b.cdouble(),
        torch.tensor(0.7, dtype=torch.float64),
        True,
    )
    got = products(w, b, torch.tensor(0.7), False)
    for result, expected in zip(got, want, strict=True):
        torch.testing.assert_close(result, expected.to(result), atol=3e-4, rtol=3e-4)


def test_coil_parameter_also_enters_rhs():
    # Keep both the measurement and the shift fixed. Only the maps move.
    maps = cplx(3, 4, 4, seed=13)
    y = cplx(3, 4, 4, seed=23)
    direction = cplx(*maps.shape, seed=29)
    probe = cplx(4, 4, seed=30)

    def gradient(m, record):
        m = m.detach().requires_grad_()
        encoding = mr.Sense(m, mask=torch.eye(4) == 0)
        x = mr.cg(encoding.N, encoding.H(y), lam=1.0, iters=80, check=1, tol=1e-7)
        loss = (probe.conj() * x).real.sum()
        (g,) = torch.autograd.grad(loss, m, create_graph=record)
        return m, g

    m, g = gradient(maps, True)
    (h,) = torch.autograd.grad(g, m, direction)
    torch.testing.assert_close(g, gradient(maps, False)[1], atol=5e-5, rtol=5e-5)
    for step in (0.003, 0.001):
        plus = gradient(maps + step * direction, False)[1]
        minus = gradient(maps - step * direction, False)[1]
        fd = (plus - minus) / (2 * step)
        assert (h - fd).norm() < 0.003 * fd.norm()


def test_shared_diagonal_forward_tangent():
    import torch.autograd.forward_ad as fw

    weights = cplx(4, 4, seed=8).requires_grad_()
    b = cplx(4, 4)
    d = cplx(4, 4, seed=20)
    with fw.dual_level():
        dual = fw.make_dual(weights, d)
        x = mr.cg(mr.Diagonal(dual).N, b, lam=1.0, iters=80, check=1, tol=1e-7)
        tangent = fw.unpack_dual(x).tangent
    want = -2 * (weights.conj() * d).real * b / (1 + weights.abs().square()).square()
    torch.testing.assert_close(tangent, want, atol=2e-5, rtol=2e-5)
