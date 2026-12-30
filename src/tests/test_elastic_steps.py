"""Finite mechanical response against an independent dense Krylov projection."""

import pytest
import torch
from mrlang._elasticity import anisotropic_steps, isotropic_steps
from mrlang._vector_differences import GridDifferences
from test_anisotropic import reference
from test_stencil import compiler  # noqa: F401


def grid(h):
    return GridDifferences(
        (0, 1), spacing=h, boundary=("periodic", "clamp"), scheme="forward"
    )


def projected(load, c, h, start, shift, rest=None):
    # The Hessian of the full real strain energy is the stiffness matrix.
    def energy(u):
        return reference(grid(h), u, c)

    stiffness = torch.autograd.functional.hessian(
        energy, torch.zeros_like(load.real), create_graph=True
    )
    if rest is not None:
        origin = torch.zeros_like(load, requires_grad=True)
        value = reference(grid(h), origin, c, rest)
        (offset,) = torch.autograd.grad(value, origin, create_graph=True)
        load = load - offset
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
@pytest.mark.parametrize("kind", ["plain", "anisotropic", "isotropic"])
def test_mixed_step_products(every, kind):
    gen = torch.Generator().manual_seed(294)
    b = torch.randn(2, 2, 3, generator=gen, dtype=torch.complex64)
    c = torch.tensor([2.0, 0.2, 0.15, 1.5, -0.1, 1.0])[:, None, None]
    c = c + 0.1 * torch.rand(6, 2, 3, generator=gen)
    args = b, torch.tensor([1.5, 0.9]), b.conj() * 0.07, torch.tensor(1.25)
    if kind == "isotropic":
        args += (torch.rand(2, 3, generator=gen), torch.tensor(0.75))
    else:
        args += (c,)
    if kind != "plain":
        args += (torch.randn(3, 2, 3, generator=gen, dtype=b.dtype),)
    directions = tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args)

    def products(inputs, dense):
        for v in inputs:
            v.requires_grad_()
        load, h, start, shift, *material = inputs
        rest = material.pop() if kind != "plain" else None
        if dense:
            if kind == "isotropic":
                lam, mu = material
                z = torch.zeros_like(lam)
                d = lam + 2 * mu
                stiffness = torch.stack((d, lam, z, d, z, z + 2 * mu))
            else:
                (stiffness,) = material
            x = projected(load, stiffness, h, start, shift, rest)
        else:
            solve = isotropic_steps if kind == "isotropic" else anisotropic_steps
            x = solve(
                grid(h),
                load,
                *material,
                eigenstrain=rest,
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


@pytest.mark.usefixtures("compiler")
def test_eigenstrain_source_forward_tangent():
    gen = torch.Generator().manual_seed(710)
    e = torch.randn(3, 2, 3, generator=gen, dtype=torch.complex64)
    geometry = grid(torch.tensor([1.5, 0.9]))
    zero = torch.zeros_like(e[:2])

    def response(rest):
        return isotropic_steps(
            geometry,
            zero,
            torch.tensor(1.0),
            torch.tensor(0.75),
            shift=1.25,
            iters=2,
            eigenstrain=rest,
        )

    # With no other load and a zero start, scaling the eigenstrain
    # scales every finite iterate by the same real factor.
    with torch.no_grad():
        x, dx = torch.func.jvp(response, (e,), (e,))
    assert x.norm() > 0.01
    torch.testing.assert_close(dx, x, rtol=2e-5, atol=2e-6)
