"""Compare packed CPU elasticity with the energy of a full strain matrix."""

import pytest
import torch
from mrlang._elasticity import elasticity
from mrlang._vector_differences import GridDifferences
from test_differences import direct
from test_stencil import compiler  # noqa: F401


def full_energy(grid, u, lam, mu):
    def row(component):
        return torch.stack(
            [
                direct(component, (a,), grid.spacing, grid.boundary, grid.scheme)
                for a in grid.axes
            ]
        )

    jac = torch.stack([row(v) for v in u])
    strain = (jac + jac.transpose(0, 1)) / 2
    trace = strain.diagonal(dim1=0, dim2=1).sum(-1)
    # Keep the quadratic smooth at zero for dense stiffness Hessians.
    return (
        0.5 * lam * (trace.conj() * trace).real
        + mu * (strain.conj() * strain).real.sum((0, 1))
    ).sum()


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("axes,scheme", [((-1, 0), "forward"), ((1, 2, 0), "central")])
def test_energy_stiffness_and_derivatives(axes, scheme):
    gen = torch.Generator().manual_seed(287)
    shape = (3, 4, 3)
    h = torch.tensor([0.75, 1.5, 1.1], dtype=torch.float64, requires_grad=True)
    grid = GridDifferences(
        axes, spacing=h, boundary=("clamp", "zero", "periodic"), scheme=scheme
    )
    u = torch.randn(
        len(axes), *shape, generator=gen, dtype=torch.complex128, requires_grad=True
    )
    v = torch.randn(u.shape, generator=gen, dtype=u.dtype)
    lam, mu = (
        torch.rand(size, generator=gen, dtype=h.dtype, requires_grad=True)
        for size in ((shape, ()) if len(axes) == 2 else ((), shape))
    )
    energy, ku = elasticity(grid, u, lam, mu)
    assert energy > 0
    ref = full_energy(grid, u, lam, mu)
    torch.testing.assert_close(energy, ref)
    args = (u, lam, mu, h)
    want = torch.autograd.grad(ref, args, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(energy, args, retain_graph=True), want
    )
    torch.testing.assert_close(ku, want[0])
    # Differentiate the stiffness itself, including mixed material and spacing terms.
    deriv = torch.autograd.grad(ku, args, v)
    torch.testing.assert_close(deriv, torch.autograd.grad(want[0], args, v))
    _, kv = elasticity(grid, v, lam, mu)
    torch.testing.assert_close(deriv[0], kv)
    torch.testing.assert_close((u.conj() * kv).sum(), (ku.conj() * v).sum())


@pytest.mark.usefixtures("compiler")
def test_translation_and_simple_shear():
    grid = GridDifferences(
        (0, 1), spacing=(1, 2), boundary=("clamp",) * 2, scheme="forward"
    )
    u = torch.ones(2, 3, 4)
    lam, mu = torch.tensor(5.0), torch.tensor(2.0)
    energy, ku = elasticity(grid, u, lam, mu)
    assert energy == 0
    torch.testing.assert_close(ku, torch.zeros_like(u))
    # Unit shear gradient on the first three columns, zero at the clamped end.
    u[0] = 2 * torch.arange(4)
    energy, ku = elasticity(grid, u, lam, mu)
    torch.testing.assert_close(energy, 9 * mu / 2)
    torch.testing.assert_close(ku.sum((1, 2)), torch.zeros(2))


def test_material_validation():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("zero",) * 2, scheme="forward"
    )
    u = torch.ones(2, 3, 4)
    with pytest.raises(ValueError, match="grid-shaped"):
        elasticity(grid, u, torch.ones(3, 1), torch.ones(()))
    with pytest.raises(TypeError, match="real dtype"):
        elasticity(grid, u, torch.ones(()), torch.ones((), dtype=torch.complex64))


@pytest.mark.usefixtures("compiler")
def test_batched_mixed_elasticity_products():
    gen = torch.Generator().manual_seed(294)
    h = torch.tensor([1.5, 0.75], dtype=torch.float64)
    u = torch.randn(2, 2, 3, generator=gen, dtype=torch.complex128)
    lam = torch.rand(2, 3, generator=gen, dtype=h.dtype)
    mu = torch.tensor(0.7, dtype=h.dtype)
    args = (u, lam, mu, h)
    directions = tuple(
        torch.randn(3, *a.shape, generator=gen, dtype=a.dtype) for a in args
    )

    def grid(spacing):
        return GridDifferences(
            (0, 1), spacing=spacing, boundary=("clamp", "periodic"), scheme="forward"
        )

    def energy(x, lmb, shear, spacing):
        return elasticity(grid(spacing), x, lmb, shear)[0]

    gradient = torch.func.grad(energy, argnums=(0, 1, 2, 3))

    def product(*direction):
        return torch.func.jvp(gradient, args, direction)[1]

    got = torch.vmap(product)(*directions)
    # Independent full-matrix strain and reverse-over-reverse products.
    primals = tuple(a.detach().requires_grad_() for a in args)
    value = full_energy(grid(primals[-1]), *primals[:-1])
    grad = torch.autograd.grad(value, primals, create_graph=True)
    for i, vector in enumerate(zip(*directions, strict=True)):
        expected = torch.autograd.grad(grad, primals, vector, retain_graph=True)
        torch.testing.assert_close(tuple(g[i] for g in got), expected)
