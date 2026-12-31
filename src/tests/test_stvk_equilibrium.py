"""Implicit finite-strain equilibrium against independent dense energy derivatives."""

import pytest
import torch
from mrlang._stvk_equilibrium import anisotropic_stvk_equilibrium
from mrlang._vector_differences import GridDifferences
from test_anisotropic_stvk import energy
from test_stencil import compiler  # noqa: F401


def geometry(h):
    return GridDifferences(
        (0, 1), spacing=h, boundary=("clamp", "periodic"), scheme="forward"
    )


def dense(goal, fixed, load, c, shift, h, rest, values):
    # Starting at the exact manufactured root, two exact Newton corrections
    # agree with its local solution through second order.
    grid = geometry(h)

    def potential(u):
        return energy(grid, u, c, rest) + ((shift * u / 2 - load) * u).sum()

    u = torch.where(fixed, values, goal)
    free = ~fixed
    for _ in range(2):
        (g,) = torch.autograd.grad(potential(u), u, create_graph=True)
        H = torch.autograd.functional.hessian(potential, u, create_graph=True)
        A = H.reshape(u.numel(), -1)[free.flatten()][:, free.flatten()]
        u = u - torch.zeros_like(u).masked_scatter(free, torch.linalg.solve(A, g[free]))
    return u


@pytest.mark.usefixtures("compiler")
def test_equilibrium_derivatives():
    rng = torch.Generator().manual_seed(287)

    def field(n):
        return torch.randn(n, 2, 3, dtype=torch.double, generator=rng)

    goal = (0.012 * field(2)).requires_grad_()
    c = goal.new_tensor([2.0, 0.2, 0.1, 1.5, 0.15, 1.2])[:, None, None] + 0.01 * field(
        6
    )
    rest = 0.004 * field(3)
    h = goal.new_tensor([0.85, 1.25])
    shift = goal.new_tensor(3.0)
    fixed = torch.zeros_like(goal, dtype=torch.bool)
    fixed[0, 0] = True
    fixed[1, 1, 1] = True
    (internal,) = torch.autograd.grad(energy(geometry(h), goal, c, rest), goal)
    goal = goal.detach()
    load = internal + shift * goal
    args = tuple(t.requires_grad_() for t in (load, c, shift, h, rest, goal.clone()))
    direction = tuple(torch.randn(t.shape, dtype=t.dtype, generator=rng) for t in args)
    probe = field(2)

    def solve(load, c, shift, h, rest, values):
        return anisotropic_stvk_equilibrium(
            geometry(h),
            load,
            c,
            shift=shift,
            iters=6,
            cg_iters=30,
            tol=1.0e-10,
            eigenstrain=rest,
            prescribed=fixed,
            values=values,
        )

    def derivatives(x):
        grad = torch.autograd.grad(x, args, probe, create_graph=True)
        curvature = torch.autograd.grad(grad, args, direction)
        return grad, curvature

    ref = dense(goal, fixed, *args)
    expected = derivatives(ref)
    u = solve(*args)
    torch.testing.assert_close(u, goal, atol=2.0e-10, rtol=0.0)
    assert torch.equal(u[fixed], goal[fixed])
    actual = derivatives(u)
    torch.testing.assert_close(actual, expected, rtol=1.0e-7, atol=2.0e-9)

    def objective(*args):
        return (solve(*args) * probe).sum()

    transformed = torch.func.jvp(
        torch.func.grad(objective, argnums=tuple(range(len(args)))), args, direction
    )
    torch.testing.assert_close(transformed, expected, rtol=1.0e-7, atol=2.0e-9)
    assert not actual[0][0][fixed].any()
    assert not actual[0][-1][~fixed].any()
    _, du = torch.func.jvp(solve, args, direction)
    s = 1.0e-6
    plus, minus = (
        dense(goal, fixed, *(a + t * d for a, d in zip(args, direction, strict=True)))
        for t in (s, -s)
    )
    torch.testing.assert_close(du, (plus - minus) / (2 * s), rtol=1.0e-7, atol=2.0e-9)


@pytest.mark.usefixtures("compiler")
def test_residual_checks_and_stability():
    grid = GridDifferences(
        (0,), spacing=(1.0,), boundary=("periodic",), scheme="forward"
    )
    c = torch.tensor([1.0])
    load = torch.tensor([[0.1, -0.2, 0.0, 0.1]])
    controls = dict(shift=torch.tensor(2.0), tol=1.0e-5)

    def solve(b, iters=6, cg_iters=20, **kwargs):
        return anisotropic_stvk_equilibrium(
            grid, b, c, iters=iters, cg_iters=cg_iters, **controls, **kwargs
        )

    with pytest.raises(RuntimeError, match="Newton.*residual"):
        solve(load, iters=1)
    with pytest.raises(RuntimeError, match="CG.*residual"):
        solve(load, cg_iters=1)
    zero = torch.zeros_like(load, requires_grad=True)
    u = solve(zero, cg_iters=1)
    assert torch.equal(u, zero)
    with pytest.raises(RuntimeError, match="CG.*residual"):
        torch.autograd.grad(u, zero, load)
    with pytest.raises(RuntimeError, match="CG.*residual"):
        torch.func.jvp(lambda b: solve(b, cg_iters=1), (zero,), (load,))
    tiny = zero.detach().double().requires_grad_()
    equilibrium = anisotropic_stvk_equilibrium(
        grid,
        tiny,
        c.double(),
        shift=torch.tensor(2.0, dtype=torch.double),
        iters=5,
        cg_iters=10,
        tol=1.0e-10,
    )
    with pytest.raises(ArithmeticError, match="checkable"):
        torch.autograd.grad(equilibrium, tiny, torch.full_like(tiny, 1.0e-250))
    # Uniform prestress has zero divergence. Its alternating mode has
    # negative curvature despite positive material and a zero residual.
    with pytest.raises(ArithmeticError, match="stable"):
        solve(zero, eigenstrain=torch.full_like(zero, 2.0))
    start = solve(load).detach().requires_grad_()
    u = solve(load.requires_grad_(), x0=start, iters=1)
    assert torch.autograd.grad(u.sum(), start, allow_unused=True)[0] is None
    with pytest.raises(ValueError, match="dominant"):
        anisotropic_stvk_equilibrium(grid, load, -c, iters=6, cg_iters=20, **controls)


@pytest.mark.usefixtures("compiler")
def test_three_dimensional_lift():
    grid = GridDifferences(
        (2, 0, 1),
        spacing=(1.0, 1.5, 0.8),
        boundary=("zero", "clamp", "periodic"),
        scheme="central",
    )
    gen = torch.Generator().manual_seed(783)
    goal = (
        0.003 * torch.randn(3, 2, 2, 3, dtype=torch.double, generator=gen)
    ).requires_grad_()
    r, s = torch.triu_indices(6, 6)
    c = (r == s).double()
    rest = goal.new_zeros(6, 2, 2, 3)
    (internal,) = torch.autograd.grad(energy(grid, goal, c, rest), goal)
    goal = goal.detach()
    fixed = torch.zeros_like(goal, dtype=torch.bool)
    fixed[0, 0] = True
    load = (internal + goal).masked_fill(fixed, torch.nan)
    values = goal.masked_fill(~fixed, torch.nan)
    u = anisotropic_stvk_equilibrium(
        grid,
        load,
        c,
        shift=goal.new_tensor(1.0),
        iters=6,
        cg_iters=50,
        tol=1.0e-9,
        prescribed=fixed,
        values=values,
    )
    torch.testing.assert_close(u, goal, atol=1.0e-10, rtol=0.0)


def test_domain():
    grid = geometry((1.0, 1.0))
    load = torch.ones(2, 2, 2)
    c = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    opts = dict(shift=torch.tensor(1.0), iters=5, cg_iters=20, tol=1.0e-5)

    def solve(b=load, **changes):
        return anisotropic_stvk_equilibrium(grid, b, c, **(opts | changes))

    with pytest.raises(TypeError, match="real"):
        solve(load.cfloat())
    with pytest.raises(TypeError, match="scalar"):
        solve(shift=torch.ones(1))
    with pytest.raises(ValueError, match="tolerance"):
        solve(tol=1.0e-14)
    with pytest.raises(ValueError, match="positive"):
        solve(shift=torch.tensor(0.0))
    with pytest.raises(ValueError, match="x0"):
        solve(x0=load[0])
    with pytest.raises(NotImplementedError, match="one forward"):
        torch.func.jvp(
            lambda b: torch.func.jvp(solve, (b,), (load,))[1], (load,), (load,)
        )
