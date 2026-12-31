"""Log-J equilibrium against direct differences and dense Newton derivatives."""

import pytest
import torch
from mrlang._finite_strain import neo_hookean
from mrlang._stvk_equilibrium import neo_hookean_equilibrium
from test_finite_strain import energy_reference
from test_stencil import compiler  # noqa: F401
from test_stvk_equilibrium import geometry


@pytest.mark.usefixtures("compiler")
def test_neo_implicit():
    gen = torch.Generator().manual_seed(844)

    def field(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.double)

    target = (0.008 * field(2, 2, 3)).requires_grad_()
    fixed = torch.zeros_like(target, dtype=torch.bool)
    fixed[0, 0] = True
    fixed[1, 1, 1] = True
    lam = 0.6 + 0.02 * field(2, 3)
    mu = target.new_tensor(0.7)
    h = target.new_tensor([0.8, 1.2])
    shift = target.new_tensor(3.0)
    rate = 0.4 + 0.01 * field(*target.shape)
    anchor = 0.02 * field(*target.shape)
    energy = energy_reference(geometry(h), target, lam, mu, neo_hookean)
    (internal,) = torch.autograd.grad(energy, target)
    goal = target.detach()
    load = internal + shift * goal + rate * (goal - anchor) + 0.1 * fixed
    args = tuple(
        a.requires_grad_()
        for a in (load, lam, mu, shift, h, goal.clone(), rate, anchor)
    )
    directions = tuple(field(*a.shape) if a.ndim else a.new_tensor(0.3) for a in args)
    probe = field(*target.shape)

    def solve(load, lam, mu, shift, h, values, rate, anchor):
        return neo_hookean_equilibrium(
            geometry(h),
            load,
            lam,
            mu,
            shift=shift,
            iters=6,
            cg_iters=30,
            tol=1.0e-10,
            prescribed=fixed,
            values=values,
            springs=(rate, anchor),
            return_reaction=True,
        )

    def reference(load, lam, mu, shift, h, values, rate, anchor):
        def potential(u):
            return (
                energy_reference(geometry(h), u, lam, mu, neo_hookean)
                + ((shift * u / 2 - load) * u + rate * (u - anchor).square() / 2).sum()
            )

        # Two dense Newton corrections from the exact root recover
        # first and second solution derivatives by quadratic convergence.
        u = torch.where(fixed, values, goal)
        free = ~fixed
        for _ in range(2):
            (g,) = torch.autograd.grad(potential(u), u, create_graph=True)
            H = torch.autograd.functional.hessian(potential, u, create_graph=True)
            S = H.reshape(u.numel(), -1)[free.flatten()][:, free.flatten()]
            u = u - torch.zeros_like(u).masked_scatter(
                free, torch.linalg.solve(S, g[free])
            )
        (g,) = torch.autograd.grad(potential(u), u, create_graph=True)
        return u, torch.where(fixed, g, 0)

    def loss(u, reaction):
        return (u * probe).sum() + reaction.square().sum()

    def products(fn):
        u, r = fn(*args)
        grad = torch.autograd.grad(loss(u, r), args, create_graph=True)
        hv = torch.autograd.grad(grad, args, directions)
        return (u, r), grad, hv

    expected = products(reference)
    got = products(solve)
    torch.testing.assert_close(got, expected, rtol=1e-7, atol=2e-9)
    torch.testing.assert_close(got[0][0], goal, rtol=0, atol=2e-10)

    def objective(*params):
        return loss(*solve(*params))

    _, derivative = torch.func.jvp(objective, args, directions)
    want = sum((g * d).sum() for g, d in zip(expected[1], directions, strict=True))
    torch.testing.assert_close(derivative, want, rtol=1e-7, atol=2e-9)
    mixed = torch.func.jvp(
        torch.func.grad(objective, argnums=tuple(range(len(args)))),
        args,
        directions,
    )
    torch.testing.assert_close(mixed, expected[1:], rtol=1e-7, atol=2e-9)


@pytest.mark.usefixtures("compiler")
def test_neo_guards():
    h = torch.ones(2)
    grid = geometry(h)
    load = torch.zeros(2, 2, 3)

    def solve(lam=1.0, **kwargs):
        return neo_hookean_equilibrium(
            grid,
            load,
            load.new_tensor(lam),
            load.new_tensor(1.0),
            shift=load.new_tensor(2.0),
            iters=5,
            cg_iters=20,
            tol=1e-5,
            **kwargs,
        )

    with pytest.raises(ValueError, match="nonnegative"):
        solve(-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        solve(float("nan"))
    start = load.clone()
    start[0, 1] = -1.1
    with pytest.raises(ValueError, match="positive determinant"):
        solve(x0=start)
    start[0, 1] = -0.5
    # Even an exact equilibrium must pass the tangent check.
    one = load.new_tensor(1.0)
    _, force, _ = neo_hookean(grid, start, one, one)
    load.copy_(force + 2 * start)
    with pytest.raises(ArithmeticError, match="stable shifted"):
        solve(x0=start)
    load.zero_()
    assert torch.equal(solve(), load)

    # A converged primal does not excuse a failed sensitivity solve.
    load.requires_grad_()
    u = neo_hookean_equilibrium(
        grid,
        load,
        one,
        one,
        shift=one,
        iters=3,
        cg_iters=1,
        tol=1e-5,
    )
    with pytest.raises(RuntimeError, match="CG.*residual"):
        torch.autograd.grad(u[0, 0, 0], load)
