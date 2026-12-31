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


def projected(
    load, c, h, start, shift, rest=None, fixed=None, values=None, springs=None
):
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
    if springs is not None:
        rate, anchor = springs
        k = k + torch.diag(rate.flatten())
        load = load + rate * anchor
    if fixed is not None:
        # Eliminate the prescribed columns, keeping only the free rows.
        rows = k[~fixed.flatten()]
        load = load[~fixed] - rows[:, fixed.flatten()] @ values[fixed]
        k = rows[:, ~fixed.flatten()]
        start = start[~fixed]
    r = load.flatten() - k @ start.flatten()
    basis = torch.stack((r, k @ r), dim=1)
    delta = basis @ torch.linalg.solve(basis.mH @ k @ basis, basis.mH @ r)
    result = start + delta.view_as(load)
    # Distinguish this finite target from the equilibrium solution.
    assert (k @ result.flatten() - load.flatten()).norm() > 0.01
    if fixed is not None:
        result = torch.where(fixed, values, 0).masked_scatter(~fixed, result)
    return result


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("every", [None, 1])
@pytest.mark.parametrize(
    "kind, pin, spring",
    [
        ("plain", False, False),
        ("anisotropic", False, False),
        ("isotropic", False, False),
        ("anisotropic", True, False),
        ("isotropic", True, False),
        ("anisotropic", True, True),
        ("isotropic", True, True),
    ],
)
def test_mixed_step_products(every, kind, pin, spring):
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
    fixed = None
    if pin:
        fixed = torch.zeros_like(b, dtype=torch.bool)
        fixed[0, 0, :] = True
        fixed[1, 1, 0] = True
        d = torch.randn(b.shape, generator=gen, dtype=b.dtype)
        b[fixed] = float("nan")
        args[2][fixed] = float("nan")
        d[~fixed] = float("nan")
        args += (d,)
    if spring:
        rate = torch.rand(b.shape, generator=gen)
        rate[0, 1, 0] = 0
        anchor = torch.randn(b.shape, generator=gen, dtype=b.dtype)
        args += (rate, anchor)
    directions = tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args)

    def products(inputs, dense):
        for v in inputs:
            v.requires_grad_()
        load, h, start, shift, *material = inputs
        springs = None
        if spring:
            *material, rate, anchor = material
            springs = (rate, anchor)
        values = material.pop() if pin else None
        rest = material.pop() if kind != "plain" else None
        if dense:
            if kind == "isotropic":
                lam, mu = material
                z = torch.zeros_like(lam)
                d = lam + 2 * mu
                stiffness = torch.stack((d, lam, z, d, z, z + 2 * mu))
            else:
                (stiffness,) = material
            x = projected(
                load, stiffness, h, start, shift, rest, fixed, values, springs
            )
        else:
            solve = isotropic_steps if kind == "isotropic" else anisotropic_steps
            x = solve(
                grid(h),
                load,
                *material,
                eigenstrain=rest,
                prescribed=fixed,
                values=values,
                springs=springs,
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


@pytest.mark.usefixtures("compiler")
def test_constrained_step_guards():
    b = torch.ones(2, 2, 3, dtype=torch.complex64)
    fixed = torch.ones_like(b, dtype=torch.bool)
    opts = dict(shift=1.0, iters=1, prescribed=fixed, values=b)
    geometry = grid(torch.ones(2))
    c = torch.zeros(6)
    with pytest.raises(ValueError, match="x0"):
        anisotropic_steps(geometry, b, c, x0=b[0], **opts)
    # No free residual remains. Returning the prescribed values alone
    # would silently take fewer steps than requested.
    with pytest.raises(ArithmeticError, match="residual"):
        anisotropic_steps(geometry, b, c, **opts)


@pytest.mark.usefixtures("compiler")
def test_one_step_compatible_lift():
    geometry = GridDifferences(
        (0,), spacing=(1.0,), boundary=("clamp",), scheme="forward"
    )
    fixed = torch.tensor([[True, False]])
    d = torch.tensor([[2.0**28, 0.0]], dtype=torch.complex64)
    b = torch.tensor([[0.0, 1.0 + 0.5j]], dtype=d.dtype)
    u = anisotropic_steps(
        geometry,
        b,
        torch.tensor([2.0]),
        shift=1.0,
        iters=1,
        prescribed=fixed,
        values=d,
        eigenstrain=-d,
    )
    torch.testing.assert_close(u[fixed], d[fixed], rtol=0, atol=0)
    torch.testing.assert_close(u[~fixed], b[~fixed] / 3)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("constrained", [False, True])
def test_one_step_spring_source(constrained):
    b = torch.ones(2, 2, 3, dtype=torch.complex64)
    geometry = grid(torch.ones(2))
    rate = torch.full_like(b.real, 2.0)
    anchor = torch.full_like(b, 3.0 + 1.0j)
    fixed = torch.zeros_like(b, dtype=torch.bool)
    if constrained:
        fixed[0, 0] = True
        # The fixed spring's absolute force would overflow in float32.
        rate[fixed] = torch.finfo(rate.dtype).max
    u = isotropic_steps(
        geometry,
        b,
        torch.tensor(0.0),
        torch.tensor(0.0),
        shift=1.0,
        iters=1,
        prescribed=fixed if constrained else None,
        values=b if constrained else None,
        springs=(rate, anchor),
    )
    torch.testing.assert_close(u[~fixed], (b[~fixed] + 2 * anchor[~fixed]) / 3)
    assert torch.equal(u[fixed], b[fixed])
    with pytest.raises(ValueError, match="nonnegative"):
        anisotropic_steps(
            geometry,
            b,
            torch.zeros(6),
            shift=1.0,
            iters=1,
            springs=(-rate, anchor),
        )
