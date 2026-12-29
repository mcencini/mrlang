"""Implicit stiffness derivatives against independent dense equilibrium."""

import pytest
import torch
from mrlang._elasticity import anisotropic_equilibrium
from test_anisotropic import reference
from test_elastic_steps import grid
from test_stencil import compiler  # noqa: F401


def solve(b, c, h, s, *, iters=60):
    return anisotropic_equilibrium(grid(h), b, c, shift=s, iters=iters, tol=5e-6)


def dense(b, c, h, s):
    k = torch.autograd.functional.hessian(
        lambda u: reference(grid(h), u, c), torch.zeros_like(b.real), create_graph=True
    )
    matrix = k.reshape(b.numel(), b.numel()).cdouble() + s * torch.eye(
        b.numel(), dtype=b.dtype
    )
    return torch.linalg.solve(matrix, b.flatten()).view_as(b)


def data():
    gen = torch.Generator().manual_seed(294)
    b = torch.randn(2, 2, 3, dtype=torch.complex64, generator=gen)
    c = torch.tensor([2.0, 0.2, 0.15, 1.5, -0.1, 1.0])[
        :, None, None
    ] + 0.1 * torch.rand(6, 2, 3, generator=gen)
    return b, c, torch.tensor([1.5, 0.9]), torch.tensor(1.25)


@pytest.mark.usefixtures("compiler")
def test_equilibrium_mixed_products():
    gen = torch.Generator().manual_seed(295)
    args = data()
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)

    def loss(x):
        return (x[0] + 0.3j * x[1]).abs().square().mean()

    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )
    y = dense(*ref)
    gradient = torch.autograd.grad(loss(y), ref, create_graph=True)
    curvature = torch.autograd.grad(
        gradient, ref, tuple(v.to(a) for a, v in zip(ref, directions, strict=True))
    )

    def objective(*values):
        return loss(solve(*values))

    forward = torch.func.jvp(
        torch.func.grad(objective, argnums=(0, 1, 2, 3)), args, directions
    )
    for a in args:
        a.requires_grad_()
    x = solve(*args)
    g = torch.autograd.grad(loss(x), args, create_graph=True)
    hv = torch.autograd.grad(g, args, directions)
    for actual, expected in zip(
        (x, *g, *hv, *forward[0], *forward[1]),
        (y, *gradient, *curvature, *gradient, *curvature),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected.to(actual), rtol=4e-4, atol=3e-5)


@pytest.mark.usefixtures("compiler")
def test_equilibrium_checks_primal_and_adjoint():
    b, c, h, s = data()
    with pytest.raises(RuntimeError, match="residual"):
        solve(b, c, h, s, iters=1)
    # A translation solves in one step. A general cotangent does not.
    load = torch.ones_like(b, requires_grad=True)
    x = solve(load, c, h, s, iters=1)
    with pytest.raises(RuntimeError, match="residual"):
        torch.autograd.grad(x, load, b)
    with pytest.raises(RuntimeError, match="residual"):
        torch.func.jvp(lambda r: solve(r, c, h, s, iters=1), (load,), (b,))


def test_equilibrium_domain():
    b, c, h, s = data()
    with pytest.raises(ValueError, match="dominant"):
        solve(b, -c, h, s)
    with pytest.raises(ValueError, match="positive"):
        solve(b, c, h, s * 0)
    c[4, 1, 0] = 4
    with pytest.raises(ValueError, match="dominant"):
        solve(b, c, h, s)
    with pytest.raises(ValueError, match="tolerance"):
        anisotropic_equilibrium(grid(h), b, c, shift=s, iters=5, tol=1e-10)
    with pytest.raises(NotImplementedError, match="one forward"):
        torch.func.jvp(
            lambda r: torch.func.jvp(lambda a: solve(a, c, h, s), (r,), (b,))[1],
            (b,),
            (b,),
        )
