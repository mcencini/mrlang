"""Component constraints against an independent dense saddle-point solve."""

import pytest
import torch
from mrlang._elasticity import anisotropic_equilibrium, isotropic_equilibrium
from test_anisotropic import reference
from test_elastic_equilibrium import data
from test_elastic_steps import grid
from test_elasticity import full_energy
from test_stencil import compiler  # noqa: F401


def constrained(energy, fixed, load, values, h, shift, *material):
    # Recover the unprojected stiffness from the full strain energy.
    k = torch.autograd.functional.hessian(
        lambda u: energy(grid(h), u, *material),
        torch.zeros_like(load.real),
        create_graph=True,
    )
    eye = torch.eye(load.numel(), dtype=load.dtype)
    a = k.reshape_as(eye) + shift * eye
    rows = eye[fixed.flatten()]
    zeros = load.new_zeros(len(rows), len(rows))
    system = torch.cat((torch.cat((a, rows.T), 1), torch.cat((rows, zeros), 1)))
    rhs = torch.cat((torch.where(fixed, 0, load).flatten(), values[fixed]))
    return torch.linalg.solve(system, rhs)[: load.numel()].reshape_as(load)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("isotropic", [False, True])
def test_prescribed_displacement(isotropic):
    gen = torch.Generator().manual_seed(659)
    b, stiffness, h, shift = data()
    d = torch.randn(b.shape, dtype=b.dtype, generator=gen)
    fixed = torch.zeros_like(b, dtype=torch.bool)
    fixed[0, 0, :] = True
    fixed[1, 1, 0] = True
    b[fixed] = float("nan")
    d[~fixed] = float("nan")
    if isotropic:
        solve, energy = isotropic_equilibrium, full_energy
        material = (torch.tensor(1.0), 0.5 + torch.rand(2, 3, generator=gen))
    else:
        solve, energy = anisotropic_equilibrium, reference
        material = (stiffness,)
    args = (b, d, h, shift, *material)
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)
    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )

    def response(load, values, spacing, s, *coeffs):
        return solve(
            grid(spacing),
            load,
            *coeffs,
            shift=s,
            iters=60,
            tol=5e-6,
            prescribed=fixed,
            values=values,
        )

    def loss(x):
        return (x[0] + 0.3j * x[1]).abs().square().mean()

    y = constrained(energy, fixed, *ref)
    want = torch.autograd.grad(loss(y), ref, create_graph=True)
    curvature = torch.autograd.grad(
        want, ref, tuple(v.to(a) for a, v in zip(ref, directions, strict=True))
    )
    grad = torch.func.grad(
        lambda *v: loss(response(*v)), argnums=tuple(range(len(args)))
    )
    g, hv = torch.func.jvp(grad, args, directions)
    x = response(*args)
    assert torch.equal(x[fixed], d[fixed])
    assert not g[0][fixed].any()
    assert not g[1][~fixed].any()
    for result, expected in zip((x, *g, *hv), (y, *want, *curvature), strict=True):
        torch.testing.assert_close(result, expected.to(result), rtol=5e-4, atol=3e-5)


def test_prescribed_requires_component_mask():
    b, c, h, s = data()
    with pytest.raises(ValueError, match="matching the load"):
        anisotropic_equilibrium(
            grid(h),
            b,
            c,
            shift=s,
            iters=60,
            tol=5e-6,
            prescribed=torch.ones_like(b[0], dtype=torch.bool),
            values=b,
        )


@pytest.mark.usefixtures("compiler")
def test_prescribed_tangent_checks_convergence():
    b, c, h, s = data()
    fixed = torch.zeros_like(b, dtype=torch.bool)
    fixed[0, 0, :] = True
    zero = torch.zeros_like(b)

    def displacement(values):
        return anisotropic_equilibrium(
            grid(h),
            zero,
            c,
            shift=s,
            iters=1,
            tol=5e-6,
            prescribed=fixed,
            values=values,
        )

    # The zero solution is exact, but changing the support values drives
    # free components through the stiffness and needs more than one step.
    assert not displacement(zero).any()
    with pytest.raises(RuntimeError, match="residual"):
        torch.func.jvp(displacement, (zero,), (b,))
