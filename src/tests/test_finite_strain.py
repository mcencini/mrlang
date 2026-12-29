"""Finite-strain residual and tangent against differentiated scalar sums."""

import pytest
import torch
from mrlang._elasticity import elasticity
from mrlang._finite_strain import stvk
from mrlang._vector_differences import GridDifferences
from test_differences import direct
from test_stencil import compiler  # noqa: F401


def energy_reference(grid, u, lam, mu):
    n = len(grid.axes)
    g = [
        [direct(v, (a,), grid.spacing, grid.boundary, grid.scheme) for a in grid.axes]
        for v in u
    ]
    trace = norm = 0
    for i in range(n):
        for j in range(n):
            quadratic = sum(row[i] * row[j] for row in g)
            e = (g[i][j] + g[j][i] + quadratic) / 2
            norm = norm + e.square()
            if i == j:
                trace = trace + e
    return (lam * trace.square() / 2 + mu * norm).sum()


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("axes", [(-1, 0), (1, 2, 0)])
def test_residual_and_tangent(axes):
    gen = torch.Generator().manual_seed(287)
    shape = (3, 4, 3)
    h = torch.tensor([0.75, 1.5, 1.1], dtype=torch.float64, requires_grad=True)
    grid = GridDifferences(
        axes, spacing=h, boundary=("clamp", "zero", "periodic"), scheme="forward"
    )
    u = (
        0.1 * torch.randn(len(axes), *shape, generator=gen, dtype=h.dtype)
    ).requires_grad_()
    v = torch.randn(u.shape, generator=gen, dtype=h.dtype)
    w = torch.randn(u.shape, generator=gen, dtype=h.dtype)
    lam, mu = (
        torch.rand(size, generator=gen, dtype=h.dtype, requires_grad=True)
        for size in ((shape, ()) if len(axes) == 2 else ((), shape))
    )
    args = (u, lam, mu, h)
    energy, r, kv = stvk(grid, u, lam, mu, direction=v)
    ref = energy_reference(grid, u, lam, mu)
    torch.testing.assert_close(energy, ref)
    want = torch.autograd.grad(ref, args, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(energy, args, retain_graph=True), want
    )
    torch.testing.assert_close(r, want[0])
    deriv = torch.autograd.grad(want[0], args, v, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(r, args, v, retain_graph=True), deriv
    )
    torch.testing.assert_close(kv, deriv[0])
    torch.testing.assert_close(
        torch.autograd.grad(kv, args, w), torch.autograd.grad(deriv[0], args, w)
    )
    _, _, kw = stvk(grid, u, lam, mu, direction=w)
    torch.testing.assert_close((kv * w).sum(), (kw * v).sum())
    # At zero strain the tangent recovers linear elasticity.
    zero = torch.zeros_like(u)
    _, r0, k0 = stvk(grid, zero, lam, mu, direction=v)
    torch.testing.assert_close(r0, zero)
    torch.testing.assert_close(k0, elasticity(grid, v, lam, mu)[1])


@pytest.mark.usefixtures("compiler")
def test_finite_rotation():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("clamp",) * 2, scheme="forward"
    )
    x, y = torch.meshgrid(torch.arange(4.0), torch.arange(5.0), indexing="ij")
    # Rotate by 90 degrees. Evaluate only where both forward edges exist.
    u = torch.stack((-y - x, x - y))
    material = ((x < 3) & (y < 4)).float()
    energy, r, tangent = stvk(grid, u, material, material)
    assert tangent is None
    assert energy == 0
    torch.testing.assert_close(r, torch.zeros_like(u))
    assert elasticity(grid, u, material, material)[0] > 0


def test_invalid_displacement():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("zero",) * 2, scheme="forward"
    )
    u = torch.zeros(2, 3, 4)
    c = torch.ones(())
    with pytest.raises(TypeError, match="real"):
        stvk(grid, u.cdouble(), c, c)
    with pytest.raises(ValueError, match="direction"):
        stvk(grid, u, c, c, direction=u[0])
    with pytest.raises(ValueError, match="grid-shaped"):
        stvk(grid, u, torch.ones(3, 1), c)
