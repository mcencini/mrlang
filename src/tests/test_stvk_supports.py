"""Finite-strain springs and constrained forces from an independent energy."""

import pytest
import torch
from mrlang._finite_strain import anisotropic_stvk_steps
from mrlang._stvk_equilibrium import anisotropic_stvk_equilibrium
from mrlang._vector_differences import GridDifferences
from test_anisotropic_stvk import energy
from test_stencil import compiler  # noqa: F401
from test_stvk_equilibrium import geometry


def dense(fixed, goal, implicit, load, c, h, shift, rest, values, rate, anchor):
    grid = geometry(h)

    def potential(u):
        return (
            energy(grid, u, c, rest)
            + ((shift * u / 2 - load) * u + rate * (u - anchor).square() / 2).sum()
        )

    free = ~fixed
    u = torch.where(fixed, values, goal if implicit else 0)
    # From the manufactured root two full Newton steps recover derivatives
    # through second order. For fixed steps minimize on span(r, Kr).
    for _ in range(2):
        (g,) = torch.autograd.grad(potential(u), u, create_graph=True)
        H = torch.autograd.functional.hessian(potential, u, create_graph=True)
        K = H.reshape(u.numel(), -1)[free.flatten()][:, free.flatten()]
        r = -g[free]
        if implicit:
            p = torch.linalg.solve(K, r)
        else:
            V = torch.stack((r, K @ r), dim=1)
            p = V @ torch.linalg.solve(V.T @ K @ V, V.T @ r)
        u = u + torch.zeros_like(u).masked_scatter(free, p)
    (balance,) = torch.autograd.grad(potential(u), u, create_graph=True)
    return u, torch.where(fixed, balance, 0)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("implicit", [True, False])
def test_spring_response(implicit):
    rng = torch.Generator().manual_seed(790)

    def field(n):
        return torch.randn(n, 2, 3, dtype=torch.double, generator=rng)

    goal = (0.01 * field(2)).requires_grad_()
    c = goal.new_tensor([2.0, 0.2, 0.1, 1.5, 0.15, 1.2])
    rest = 0.004 * field(3)
    h = goal.new_tensor([0.85, 1.25])
    shift = goal.new_tensor(3.0)
    fixed = torch.zeros_like(goal, dtype=torch.bool)
    fixed[0, 0] = True
    fixed[1, 1, 1] = True
    rate = field(2).square() + 0.1
    anchor = 0.02 * field(2)
    (internal,) = torch.autograd.grad(energy(geometry(h), goal, c, rest), goal)
    goal = goal.detach()
    load = internal + shift * goal + rate * (goal - anchor) - fixed * 0.25
    args = tuple(
        t.requires_grad_()
        for t in (load, c, h, shift, rest, goal.clone(), rate, anchor)
    )
    direction = tuple(torch.randn(t.shape, dtype=t.dtype, generator=rng) for t in args)
    probe = field(2), field(2)

    def solve(load, c, h, shift, rest, values, rate, anchor):
        kw = dict(
            shift=shift,
            eigenstrain=rest,
            prescribed=fixed,
            values=values,
            springs=(rate, anchor),
            return_reaction=True,
        )
        if implicit:
            return anisotropic_stvk_equilibrium(
                geometry(h), load, c, iters=7, cg_iters=30, tol=1.0e-10, **kw
            )
        return anisotropic_stvk_steps(
            geometry(h), load, c, iters=2, cg_iters=2, checkpoint_every=1, **kw
        )

    def derivatives(result):
        g = torch.autograd.grad(result, args, probe, create_graph=True)
        return g, torch.autograd.grad(g, args, direction)

    actual = solve(*args)
    expected = dense(fixed, goal, implicit, *args)
    assert not actual[1][~fixed].any()
    if implicit:
        torch.testing.assert_close(actual[0], goal, rtol=0.0, atol=2e-10)
        torch.testing.assert_close(
            actual[1], 0.25 * fixed.double(), rtol=0.0, atol=2e-10
        )
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=2e-10)
    reference = derivatives(expected)
    torch.testing.assert_close(derivatives(actual), reference, rtol=1e-7, atol=2e-9)
    if implicit:
        _, jvp = torch.func.jvp(solve, args, direction)

        def pair(a, b):
            return sum((x * y).sum() for x, y in zip(a, b, strict=True))

        torch.testing.assert_close(
            pair(probe, jvp), pair(reference[0], direction), rtol=1e-7, atol=2e-9
        )


@pytest.mark.usefixtures("compiler")
def test_shared_motion_at_large_rate():
    grid = GridDifferences(
        (0,), spacing=(1.0,), boundary=("periodic",), scheme="forward"
    )
    load = torch.ones(1, 4)
    values = torch.full_like(load, 2.0, requires_grad=True)
    rate = torch.full_like(load, 2.0e38)
    kw = dict(
        shift=torch.tensor(1.0),
        iters=2,
        cg_iters=5,
        tol=1.0e-5,
        prescribed=torch.ones_like(load, dtype=torch.bool),
        values=values,
        return_reaction=True,
    )

    def solve(anchor):
        return anisotropic_stvk_equilibrium(
            grid, load, torch.ones(1), springs=(rate, anchor), **kw
        )

    u, reaction = solve(values)
    assert torch.equal(u, values) and torch.equal(reaction, load)
    (g,) = torch.autograd.grad(4 * reaction.sum(), values)
    assert torch.equal(g, 4 * load)
    # Equal data can still have an independent anchor derivative.
    anchor = values.detach().clone().requires_grad_()
    _, reaction = solve(anchor)
    (g,) = torch.autograd.grad(reaction.sum(), anchor)
    assert torch.equal(g, -rate)
    with pytest.raises(RuntimeError, match="nonfinite support"):
        solve(-values)


@pytest.mark.parametrize(
    "method", [anisotropic_stvk_steps, anisotropic_stvk_equilibrium]
)
def test_invalid_supports(method):
    grid = geometry((1.0, 1.0))
    load = torch.ones(2, 2, 2)
    c = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    kw = dict(iters=1, cg_iters=1, shift=torch.tensor(1.0))
    if method is anisotropic_stvk_equilibrium:
        kw["tol"] = 1.0e-5
    with pytest.raises(ValueError, match="prescribed"):
        method(grid, load, c, return_reaction=True, **kw)
    with pytest.raises(ValueError, match="nonnegative"):
        method(grid, load, c, springs=(-load, load), **kw)
    with pytest.raises(TypeError, match="anchors"):
        method(grid, load, c, springs=(load, load.double()), **kw)
    with pytest.raises(ValueError, match="finite load"):
        method(
            grid,
            load * torch.nan,
            c,
            return_reaction=True,
            prescribed=load.bool(),
            values=load,
            **kw,
        )


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize(
    "method", [anisotropic_stvk_steps, anisotropic_stvk_equilibrium]
)
def test_free_translation_without_load(method):
    grid = GridDifferences(
        (0,), spacing=(1.0,), boundary=("periodic",), scheme="forward"
    )
    load = torch.zeros(1, 4)
    rate = torch.ones_like(load, requires_grad=True)
    anchor = torch.ones_like(load, requires_grad=True)
    kw = dict(iters=1, cg_iters=1, shift=torch.tensor(1.0))
    if method is anisotropic_stvk_equilibrium:
        kw["tol"] = 1.0e-5
    u = method(grid, load, torch.ones(1), springs=(rate, anchor), **kw)
    g, h = torch.autograd.grad(u.sum(), (rate, anchor))
    torch.testing.assert_close(u, anchor / 2)
    torch.testing.assert_close(g, anchor / 4)
    torch.testing.assert_close(h, anchor / 2)
