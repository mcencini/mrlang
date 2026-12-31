"""Finite-strain anisotropy against an explicit dense energy per site."""

import pytest
import torch
from mrlang._elasticity import anisotropic
from mrlang._finite_strain import anisotropic_stvk, stvk
from mrlang._vector_differences import GridDifferences
from test_differences import direct
from test_stencil import compiler  # noqa: F401


def energy(grid, u, c, rest):
    # Build F directly, then use the complete symmetric stiffness matrix.
    d = len(grid.axes)
    f = torch.stack(
        [
            torch.stack(
                [
                    direct(row, (a,), grid.spacing, grid.boundary, grid.scheme)
                    for a in grid.axes
                ],
                dim=-1,
            )
            for row in u
        ],
        dim=-2,
    ) + torch.eye(d, dtype=u.dtype)
    e = (f.mT @ f - torch.eye(d, dtype=u.dtype)) / 2
    i, j = torch.triu_indices(d, d, offset=1)
    v = torch.cat([e.diagonal(dim1=-2, dim2=-1), 2**0.5 * e[..., i, j]], dim=-1)
    v = v.movedim(-1, 0) - rest
    n = len(v)
    r, s = torch.triu_indices(n, n)
    index = torch.empty(n, n, dtype=torch.long)
    index[r, s] = index[s, r] = torch.arange(len(c))
    return torch.einsum("i...,ij...,j...->", v, c[index], v) / 2


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("axes, shared", [((1, 0), True), ((2, 0, 1), False)])
def test_anisotropic_green(axes, shared):
    h = torch.tensor([0.8, 1.25, 0.75], dtype=torch.float64, requires_grad=True)
    grid = GridDifferences(
        axes, spacing=h, boundary=("clamp", "zero", "periodic"), scheme="forward"
    )
    rng = torch.Generator().manual_seed(287)
    shape = (2, 3, 2)

    def field(n, site=True):
        return (
            0.1
            * torch.randn((n, *shape) if site else (n,), dtype=h.dtype, generator=rng)
        ).requires_grad_()

    m = len(grid.pairs)
    k = m * (m + 1) // 2
    c = field(k, not shared)
    u, rest = field(len(axes)), field(m)
    v, w = field(len(axes)).detach(), field(len(axes)).detach()
    args = u, c, rest, h
    value, force, tangent = anisotropic_stvk(grid, u, c, direction=v, eigenstrain=rest)
    ref = energy(grid, u, c, rest)
    torch.testing.assert_close(value, ref)
    grad = torch.autograd.grad(ref, args, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(value, args, retain_graph=True), grad
    )
    torch.testing.assert_close(force, grad[0])
    second = torch.autograd.grad(grad[0], args, v, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(force, args, v, retain_graph=True), second
    )
    torch.testing.assert_close(tangent, second[0])
    torch.testing.assert_close(
        torch.autograd.grad(tangent, args, w), torch.autograd.grad(second[0], args, w)
    )
    # With no prestress the tangent at the origin is small-strain stiffness.
    at_zero = anisotropic_stvk(grid, torch.zeros_like(u), c, direction=v)
    torch.testing.assert_close(at_zero[2], anisotropic(grid, v, c)[1])


@pytest.mark.usefixtures("compiler")
def test_isotropic_reduction():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("clamp",) * 2, scheme="forward"
    )
    u = torch.arange(12, dtype=torch.float64).view(2, 2, 3) / 32
    c = u.new_tensor([7, 3, 0, 7, 0, 4])
    rest = torch.full((3, 2, 3), 0.02, dtype=u.dtype)
    kw = dict(direction=u.flip(1), eigenstrain=rest)
    torch.testing.assert_close(
        anisotropic_stvk(grid, u, c, **kw),
        stvk(grid, u, u.new_tensor(3), u.new_tensor(2), **kw),
    )
    with pytest.raises(ValueError, match="6 stiffness"):
        anisotropic_stvk(grid, u, c[:-1])
    with pytest.raises(TypeError, match="real"):
        anisotropic_stvk(grid, u.cdouble(), c)
