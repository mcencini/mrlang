"""Small-strain anisotropy against a full strain and dense channel matrix."""

import pytest
import torch
from mrlang._elasticity import anisotropic, elasticity
from mrlang._vector_differences import GridDifferences
from test_differences import direct
from test_stencil import compiler  # noqa: F401


def reference(grid, u, c, eigenstrain=None):
    jac = torch.stack(
        [
            torch.stack(
                [
                    direct(v, (a,), grid.spacing, grid.boundary, grid.scheme)
                    for a in grid.axes
                ]
            )
            for v in u
        ]
    )
    e = (jac + jac.transpose(0, 1)) / 2
    n = len(grid.axes)
    i, j = torch.triu_indices(n, n, offset=1)
    strain = torch.cat((e.diagonal(dim1=0, dim2=1).movedim(-1, 0), 2**0.5 * e[i, j]))
    if eigenstrain is not None:
        strain = strain - eigenstrain
    # Expand the upper triangle independently of the production contraction.
    size = strain.shape[0]
    idx = torch.zeros(size, size, dtype=torch.long)
    r, s = torch.triu_indices(size, size)
    idx[r, s] = idx[s, r] = torch.arange(len(c))
    stress = torch.einsum("ij...,j...->i...", c[idx].to(u.dtype), strain)
    return 0.5 * (strain.conj() * stress).real.sum()


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("axes,shared", [((1, 0), False), ((2, 0, 1), True)])
def test_anisotropic_mixed_products(axes, shared):
    gen = torch.Generator().manual_seed(294)
    h = torch.tensor([1.5, 0.75, 1.1], dtype=torch.float64)
    u = torch.randn(len(axes), 2, 3, 4, generator=gen, dtype=torch.complex128)
    c = torch.randn((21,) if shared else (6, 2, 3, 4), generator=gen, dtype=h.dtype)
    args = (u, c, h)
    direction = tuple(torch.randn(v.shape, generator=gen, dtype=v.dtype) for v in args)

    def grid(spacing):
        return GridDifferences(
            axes,
            spacing=spacing,
            boundary=("clamp", "periodic", "zero"),
            scheme="forward",
        )

    def energy(x, material, spacing):
        return anisotropic(grid(spacing), x, material)[0]

    value, action = anisotropic(grid(h), u, c)
    grad = torch.func.grad(energy, argnums=(0, 1, 2))
    got, product = torch.func.jvp(grad, args, direction)
    a, b, d = (v.clone().requires_grad_() for v in args)
    ref = reference(grid(d), a, b)
    want = torch.autograd.grad(ref, (a, b, d), create_graph=True)
    torch.testing.assert_close(value, ref)
    torch.testing.assert_close(action, want[0])
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(product, torch.autograd.grad(want, (a, b, d), direction))


@pytest.mark.usefixtures("compiler")
def test_isotropic_limit():
    grid = GridDifferences(
        (0, 1), spacing=(1, 2), boundary=("periodic", "clamp"), scheme="forward"
    )
    u = torch.arange(24.0).reshape(2, 3, 4)
    lam, mu = torch.tensor(5.0), torch.tensor(2.0)
    c = torch.tensor([9.0, 5.0, 0.0, 9.0, 0.0, 4.0])
    torch.testing.assert_close(anisotropic(grid, u, c), elasticity(grid, u, lam, mu))


def test_invalid_material():
    grid = GridDifferences(
        (0, 1), spacing=(1, 2), boundary=("periodic", "clamp"), scheme="forward"
    )
    u = torch.zeros(2, 3, 4)
    with pytest.raises(ValueError, match="6 stiffness"):
        anisotropic(grid, u, torch.ones(3, 3))
    with pytest.raises(TypeError, match="real dtype"):
        anisotropic(grid, u, torch.ones(6, dtype=torch.complex64))
