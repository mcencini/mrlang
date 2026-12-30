"""Component constraints against an independent dense saddle-point solve."""

import pytest
import torch
from mrlang._elasticity import anisotropic_equilibrium, isotropic_equilibrium
from test_anisotropic import reference
from test_elastic_equilibrium import data
from test_elastic_steps import grid
from test_elasticity import full_energy
from test_stencil import compiler  # noqa: F401


def constrained(
    energy, fixed, load, values, h, shift, *material, reactions=False, springs=None
):
    # Recover the unprojected stiffness from the full strain energy.
    k = torch.autograd.functional.hessian(
        lambda u: energy(grid(h), u, *material),
        torch.zeros_like(load.real),
        create_graph=True,
    )
    eye = torch.eye(load.numel(), dtype=load.dtype)
    a = k.reshape_as(eye) + shift * eye
    if springs is not None:
        rate, anchor = springs
        a = a + torch.diag(rate.flatten())
        load = load + rate * anchor
    rows = eye[fixed.flatten()]
    zeros = load.new_zeros(len(rows), len(rows))
    system = torch.cat((torch.cat((a, rows.T), 1), torch.cat((rows, zeros), 1)))
    applied = load if reactions else torch.where(fixed, 0, load)
    rhs = torch.cat((applied.flatten(), values[fixed]))
    z = torch.linalg.solve(system, rhs)
    u = z[: load.numel()].reshape_as(load)
    if reactions:
        # A u + R.T lambda = applied, so the support force is -R.T lambda.
        return u, -(rows.T @ z[load.numel() :]).reshape_as(load)
    return u


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("isotropic", [False, True])
@pytest.mark.parametrize(
    "reactions, spring", [(False, False), (True, False), (True, True)]
)
def test_prescribed_displacement(isotropic, reactions, spring):
    gen = torch.Generator().manual_seed(659)
    b, stiffness, h, shift = data()
    d = torch.randn(b.shape, dtype=b.dtype, generator=gen)
    fixed = torch.zeros_like(b, dtype=torch.bool)
    fixed[0, 0, :] = True
    fixed[1, 1, 0] = True
    if not reactions:
        b[fixed] = float("nan")
    d[~fixed] = float("nan")
    if isotropic:
        solve, energy = isotropic_equilibrium, full_energy
        material = (torch.tensor(1.0), 0.5 + torch.rand(2, 3, generator=gen))
    else:
        solve, energy = anisotropic_equilibrium, reference
        material = (stiffness,)
    args = (b, d, h, shift, *material)
    if spring:
        rate = torch.rand(b.shape, generator=gen)
        rate[0, 0, 0] = 0
        anchor = torch.randn(b.shape, dtype=b.dtype, generator=gen)
        args += (rate, anchor)
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)
    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )

    def response(load, values, spacing, s, *coeffs):
        return solve(
            grid(spacing),
            load,
            *coeffs[: len(material)],
            shift=s,
            iters=60,
            tol=5e-6,
            prescribed=fixed,
            values=values,
            return_reaction=reactions,
            springs=coeffs[-2:] if spring else None,
        )

    def loss(output):
        x = output[1] if reactions else output
        return (x[0] + 0.3j * x[1]).abs().square().mean()

    y = constrained(
        energy,
        fixed,
        *ref[: 4 + len(material)],
        reactions=reactions,
        springs=ref[-2:] if spring else None,
    )
    want = torch.autograd.grad(loss(y), ref, create_graph=True)
    curvature = torch.autograd.grad(
        want, ref, tuple(v.to(a) for a, v in zip(ref, directions, strict=True))
    )
    grad = torch.func.grad(
        lambda *v: loss(response(*v)), argnums=tuple(range(len(args)))
    )
    g, hv = torch.func.jvp(grad, args, directions)
    x = response(*args)
    if reactions:
        x, force = x
        y, expected_force = y
        assert not force[~fixed].any()
        assert g[0][fixed].abs().sum() > 0
        torch.testing.assert_close(
            force, expected_force.to(force), rtol=5e-4, atol=3e-5
        )
    else:
        assert not g[0][fixed].any()
    if spring:
        assert g[-2][0, 0, 0].abs() > 0
        assert g[-1][0, 0, 0] == 0
    assert torch.equal(x[fixed], d[fixed])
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


def test_support_force_requires_finite_applied_load():
    b, c, h, s = data()
    opts = dict(shift=s, iters=60, tol=5e-6, return_reaction=True)
    with pytest.raises(ValueError, match="prescribed"):
        anisotropic_equilibrium(grid(h), b, c, **opts)
    fixed = torch.ones_like(b, dtype=torch.bool)
    b[fixed] = float("nan")
    with pytest.raises(ValueError, match="finite load"):
        anisotropic_equilibrium(
            grid(h), b, c, prescribed=fixed, values=torch.zeros_like(b), **opts
        )


@pytest.mark.usefixtures("compiler")
def test_distributed_springs_without_constraints():
    b, _, h, s = data()
    zero = torch.tensor(0.0)
    rate = torch.arange(b.numel(), dtype=torch.float32).reshape_as(b)
    anchor = 0.4j * b

    def solve(springs):
        return isotropic_equilibrium(
            grid(h), b, zero, zero, shift=s, iters=50, tol=5e-6, springs=springs
        )

    u = solve((rate, anchor))
    torch.testing.assert_close(
        u, (b + rate * anchor) / (s + rate), rtol=2e-5, atol=1e-5
    )
    with pytest.raises(ValueError, match="nonnegative"):
        solve((-rate, anchor))
    with pytest.raises(TypeError, match="shape"):
        solve((rate[0], anchor))
    anchor[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        solve((rate, anchor))


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("rate", [2.0**28, torch.finfo(torch.float32).max])
def test_stiff_spring_at_prescribed_component(rate):
    # A spring with zero extension contributes no force. Its two absolute
    # position terms can each swamp the external load or even overflow.
    b, _, h, _ = data()
    fixed = torch.zeros_like(b, dtype=torch.bool)
    fixed[0, 0, 0] = True
    rates = fixed.float() * rate
    d = torch.full_like(b, 2.0 + 1.0j)
    b[fixed] = 0.5 + 0.25j
    zero = torch.tensor(0.0)

    def loss(load, shift, motion, anchor=None):
        _, force = isotropic_equilibrium(
            grid(h),
            load,
            zero,
            zero,
            shift=shift,
            iters=10,
            tol=5e-6,
            prescribed=fixed,
            values=motion,
            springs=(rates, motion if anchor is None else anchor),
            return_reaction=True,
        )
        return (force.conj() * force).real.sum()

    def expected(load, shift, motion):
        force = torch.where(fixed, shift * motion - load, 0)
        return (force.conj() * force).real.sum()

    args = b, torch.tensor(1.0), d
    directions = torch.ones_like(b), torch.tensor(0.25), 0.3j * d
    torch.testing.assert_close(loss(*args), expected(*args))
    # Equal independent inputs still take the extension-based force path.
    torch.testing.assert_close(loss(*args, anchor=d.clone()), expected(*args))

    def products(fn):
        grad = torch.func.grad(fn, argnums=(0, 1, 2))
        return torch.func.jvp(grad, args, directions)

    torch.testing.assert_close(products(loss), products(expected))


@pytest.mark.usefixtures("compiler")
def test_independent_support_motion_sharing_storage():
    b, _, h, s = data()
    fixed = torch.zeros_like(b, dtype=torch.bool)
    fixed[0, 0, 0] = True
    rates = torch.full_like(b.real, 4.0)
    zero = torch.tensor(0.0)

    def loss(values, anchor):
        u, force = isotropic_equilibrium(
            grid(h),
            b,
            zero,
            zero,
            shift=s,
            iters=10,
            tol=5e-6,
            prescribed=fixed,
            values=values,
            springs=(rates, anchor),
            return_reaction=True,
        )
        return (u.real + force.real).sum()

    # Distinct leaves can point to the same storage. Their partial
    # derivatives at zero extension still include the individual rates.
    motion = torch.ones_like(b, requires_grad=True)
    separate = motion.detach().requires_grad_()
    expected = (
        torch.where(fixed, 1 + s + rates, 0).to(b),
        torch.where(fixed, -rates, rates / (s + rates)).to(b),
    )
    g = torch.autograd.grad(loss(motion, separate), (motion, separate))
    torch.testing.assert_close(g, expected)
    # torch.func treats separate argument positions as independent.
    partials = torch.func.grad(loss, argnums=(0, 1))(motion, motion)
    torch.testing.assert_close(partials, expected)
    # Free springs remain sensitive to shared anchor motion.
    tied = torch.func.grad(lambda x: loss(x, x))(motion)
    torch.testing.assert_close(tied, expected[0] + expected[1])
