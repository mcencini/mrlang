"""Finite mechanical response against an independent dense Krylov projection."""

import pytest
import torch
from mrlang._elasticity import anisotropic_steps
from mrlang._vector_differences import GridDifferences
from test_anisotropic import reference
from test_stencil import compiler  # noqa: F401


def grid(h):
    return GridDifferences(
        (0, 1), spacing=h, boundary=("periodic", "clamp"), scheme="forward"
    )


def projected(load, c, h, start, shift):
    # The Hessian of the full real strain energy is the stiffness matrix.
    def energy(u):
        return reference(grid(h), u, c)

    stiffness = torch.autograd.functional.hessian(
        energy, torch.zeros_like(load.real), create_graph=True
    )
    n = load.numel()
    k = stiffness.reshape(n, n).cdouble() + shift * torch.eye(n, dtype=torch.complex128)
    r = load.flatten() - k @ start.flatten()
    basis = torch.stack((r, k @ r), dim=1)
    delta = basis @ torch.linalg.solve(basis.mH @ k @ basis, basis.mH @ r)
    result = start + delta.view_as(load)
    # Distinguish this finite target from the equilibrium solution.
    assert (k @ result.flatten() - load.flatten()).norm() > 0.01
    return result


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("every", [None, 1])
def test_mixed_step_products(every):
    gen = torch.Generator().manual_seed(294)
    b = torch.randn(2, 2, 3, generator=gen, dtype=torch.complex64)
    c = torch.tensor([2.0, 0.2, 0.15, 1.5, -0.1, 1.0])[:, None, None]
    c = c + 0.1 * torch.rand(6, 2, 3, generator=gen)
    args = b, c, torch.tensor([1.5, 0.9]), b.conj() * 0.07, torch.tensor(1.25)
    directions = tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args)

    def products(inputs, dense):
        for v in inputs:
            v.requires_grad_()
        load, material, h, start, shift = inputs
        if dense:
            x = projected(*inputs)
        else:
            x = anisotropic_steps(
                grid(h),
                load,
                material,
                shift=shift,
                iters=2,
                x0=start,
                checkpoint_every=every,
            )
        objective = (x[0] + 0.3j * x[1]).abs().square().mean()
        g = torch.autograd.grad(objective, inputs, create_graph=True)
        return (
            x,
            *g,
            *torch.autograd.grad(
                g,
                inputs,
                tuple(d.to(v) for d, v in zip(directions, inputs, strict=True)),
            ),
        )

    expected = products(
        tuple(v.cdouble() if v.is_complex() else v.double() for v in args), True
    )
    got = products(args, False)
    for result, ref in zip(got, expected, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=2e-5, rtol=3e-4)


@pytest.mark.usefixtures("compiler")
def test_breakdown_and_shape():
    h = torch.ones(2)
    c = torch.zeros(6)
    b = torch.ones(2, 2, 3, dtype=torch.complex64)
    with pytest.raises(ArithmeticError, match="curvature"):
        anisotropic_steps(grid(h), b, c, shift=0.0, iters=1)
    with pytest.raises(ValueError, match="channels"):
        anisotropic_steps(grid(h), b[0], c, shift=1.0, iters=2)
