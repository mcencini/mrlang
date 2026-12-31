"""Lamé stability and implicit sensitivities against full strain energies."""

import pytest
import torch
from mrlang._elasticity import isotropic_equilibrium
from mrlang._vector_differences import GridDifferences
from test_elasticity import full_energy
from test_stencil import compiler  # noqa: F401


def grid(h):
    return GridDifferences(
        (2, 0, 1), spacing=h, boundary=("periodic", "clamp", "zero"), scheme="forward"
    )


def solve(b, lam, mu, h, s):
    return isotropic_equilibrium(grid(h), b, lam, mu, shift=s, iters=100, tol=5e-6)


def dense(b, lam, mu, h, s):
    k = torch.autograd.functional.hessian(
        lambda u: full_energy(grid(h), u, lam, mu),
        torch.zeros_like(b.real),
        create_graph=True,
    )
    matrix = k.reshape(b.numel(), b.numel()).cdouble() + s * torch.eye(
        b.numel(), dtype=b.dtype
    )
    return torch.linalg.solve(matrix, b.flatten()).view_as(b)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("spatial_lambda", [False, True])
def test_lame_equilibrium(spatial_lambda):
    gen = torch.Generator().manual_seed(294)
    b = torch.randn(3, 2, 2, 2, dtype=torch.complex64, generator=gen)
    delta = torch.rand(2, 2, 2, generator=gen) * 0.1
    # Positive volumetric eigenvalue, but the normal-strain rows satisfy
    # lambda + 2 mu < 2 lambda in 3D, outside the dominance certificate.
    lam, mu = (
        (3.0 + delta, torch.tensor(0.75))
        if spatial_lambda
        else (torch.tensor(3.0), 0.75 + delta)
    )
    args = (b, lam, mu, torch.tensor([1.5, 0.9, 1.0]), torch.tensor(2.0))
    directions = tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args)

    def loss(x):
        return (x[0] + 0.5j * x[2]).abs().square().mean()

    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )
    y = dense(*ref)
    want = torch.autograd.grad(loss(y), ref, create_graph=True)
    curvature = torch.autograd.grad(
        want, ref, tuple(v.to(a) for a, v in zip(ref, directions, strict=True))
    )

    def objective(*values):
        return loss(solve(*values))

    grad = torch.func.grad(objective, argnums=(0, 1, 2, 3, 4))
    g, hv = torch.func.jvp(grad, args, directions)
    for result, expected in zip(
        (solve(*args), *g, *hv), (y, *want, *curvature), strict=True
    ):
        torch.testing.assert_close(result, expected.to(result), rtol=5e-4, atol=3e-5)


@pytest.mark.usefixtures("compiler")
def test_semidefinite_limit_and_invalid_local_coefficients():
    b = torch.ones(3, 2, 2, 2, dtype=torch.complex64)
    zero = torch.zeros(())
    h = torch.ones(3)
    s = torch.tensor(2.0)
    torch.testing.assert_close(solve(b, zero, zero, h, s), b / s)
    for lam, mu in (
        (-1.0, 1.0),
        (1.0, -0.01),
        (float("inf"), 1.0),
        (1.0, float("nan")),
    ):
        a, c = torch.ones_like(b[0].real), torch.ones_like(b[0].real)
        a[1, 1, 1], c[1, 1, 1] = lam, mu
        with pytest.raises(ValueError, match="moduli"):
            solve(b, a, c, h, s)
