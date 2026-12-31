"""Coupled face metrics checked against dense incidence and site matrices."""

import pytest
import torch
from mrlang._face_flux import dirichlet_poisson, face_diffusion, face_equilibrium
from test_stencil import compiler  # noqa: F401


def dense(mask, w, B, h, periodic):
    # One row per outgoing face, grouped by source site.
    ny, nx = mask.shape
    D = w.new_zeros(ny * nx, 2, ny * nx)
    for i in range(ny):
        for j in range(nx):
            if not mask[i, j]:
                continue
            p = i * nx + j
            for k, (a, b) in enumerate(((i + 1, j), (i, j + 1))):
                if periodic:
                    b %= nx
                if a < ny and b < nx and mask[a, b]:
                    D[p, k, p] -= 1
                    D[p, k, a * nx + b] += 1
    D = D / h[:, None]
    if B.ndim > 2:
        B = B.flatten(2).permute(2, 0, 1)
    M = torch.diag(w) + B.mT @ B
    return (D.mT @ M @ D).sum(0)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("shared", [True, False])
def test_coupled_faces(shared):
    active = torch.ones(3, 5, dtype=torch.bool)
    active[1, 1] = False
    rng = torch.Generator().manual_seed(807)
    x = torch.randn(3, 5, dtype=torch.complex64, generator=rng)
    B = torch.randn((3, 2) if shared else (3, 2, 3, 5), generator=rng) * 0.4
    h = torch.tensor([1.2, 0.8])
    w = torch.tensor([0.6, 0.9])
    kw = dict(
        axes=(0, 1), boundary=("closed", "periodic"), active=active, spacing=h, factor=B
    )
    args = tuple(a.requires_grad_() for a in (x, w, B, h))
    A = dense(active, w.double(), B.double(), h.double(), True).to(torch.complex128)
    actual = face_diffusion(x, w, **kw)
    expected = (A @ x.flatten().to(A)).view_as(x)
    torch.testing.assert_close(actual, expected.to(x), rtol=1e-5, atol=2e-6)
    assert actual.sum().abs() < 5e-6 and actual[1, 1] == 0
    assert (actual.conj() * x).sum().real >= 0
    shift = torch.tensor(1.5)
    u = face_equilibrium(x, w, shift=shift, iters=50, tol=5e-6, **kw)
    rhs = torch.where(active, x, 0).flatten().to(A)
    v = torch.linalg.solve(A + shift * torch.eye(A.shape[0]), rhs).view_as(x)
    torch.testing.assert_close(u, v.to(x), rtol=3e-5, atol=1e-5)
    probe = torch.randn(x.shape, dtype=x.dtype, generator=rng)
    want = torch.autograd.grad(v, args, probe.to(v))
    got = torch.autograd.grad(u, args, probe)
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)


@pytest.mark.usefixtures("compiler")
def test_dirichlet_curvature():
    rng = torch.Generator().manual_seed(808)

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.double)

    mask = torch.ones(4, 5, dtype=torch.bool)
    fixed = mask.clone()
    fixed[1:-1, 1:-1] = False
    b = rand(4, 5)
    u = rand(4, 5)
    B = rand(1, 2, 4, 5)
    w = b.new_tensor([0.8, 0.5])
    h = b.new_tensor([0.7, 1.3])
    args = tuple(a.requires_grad_() for a in (b, u, w, h, B))
    A = dense(mask, w, B, h, False)
    free = ~fixed.flatten()
    lift = torch.where(fixed, u, 0)
    y = torch.linalg.solve(A[free][:, free], b[~fixed] - A[free] @ lift.flatten())
    expected = lift.masked_scatter(~fixed, y)
    actual = dirichlet_poisson(
        b, w, spacing=h, active=mask, values=u, factor=B, iters=30, tol=1e-11
    )
    directions = tuple(rand(*a.shape) for a in args)

    def products(result):
        g = torch.autograd.grad(result.square().sum(), args, create_graph=True)
        return result, g, torch.autograd.grad(g, args, directions)

    torch.testing.assert_close(
        products(actual), products(expected), rtol=1e-8, atol=1e-9
    )


@pytest.mark.usefixtures("compiler")
def test_closed_columns():
    x = torch.arange(6, dtype=torch.float).reshape(2, 3)

    def run(B):
        return face_diffusion(
            x,
            torch.zeros(2),
            axes=(0, 1),
            spacing=(1.0, 1.0),
            boundary=("closed", "closed"),
            factor=B,
        )

    B = torch.ones(1, 2, 2, 3)
    ref = run(B)
    B[:, 0, -1] = torch.nan
    B[:, 1, :, -1] = torch.nan
    torch.testing.assert_close(run(B), ref)
    with pytest.raises(ValueError, match="finite factor"):
        run(B.flip(-1))
    with pytest.raises(ValueError, match="shape"):
        run(torch.ones(1, 3))
