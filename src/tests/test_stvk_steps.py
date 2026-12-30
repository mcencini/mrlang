"""Finite Newton–CG iterates against a dense energy and Krylov projection."""

import pytest
import torch
from mrlang._elasticity import anisotropic_steps
from mrlang._finite_strain import anisotropic_stvk_steps
from mrlang._vector_differences import GridDifferences
from test_anisotropic_stvk import energy
from test_stencil import compiler  # noqa: F401


def _dense(grid, load, c, shift, start, rest, fixed, values):
    def potential(u):
        return energy(grid, u, c, rest) + (shift * u / 2 - load).flatten() @ u.flatten()

    free = ~fixed
    u = torch.where(fixed, values, start)
    for _ in range(2):
        (g,) = torch.autograd.grad(potential(u), u, create_graph=True)
        h = torch.autograd.functional.hessian(potential, u, create_graph=True)
        k = h.reshape(u.numel(), -1)[free.flatten()][:, free.flatten()]
        r = -g[free]
        # The two-step solution minimizes the quadratic on span(r, Kr).
        v = torch.stack((r, k @ r), dim=1)
        step = v @ torch.linalg.solve(v.T @ k @ v, v.T @ r)
        u = u + torch.zeros_like(u).masked_scatter(free, step)
    return u


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("checkpoint", [None, 1])
def test_constrained_newton(checkpoint):
    rng = torch.Generator().manual_seed(287)

    def field(n):
        return torch.randn(n, 2, 3, generator=rng, dtype=torch.double)

    args = (
        field(2) * 0.1,
        torch.tensor([3, 0.5, 0.1, 2, 0.2, 1.5], dtype=torch.double),
        torch.tensor(2.0, dtype=torch.double),
        field(2) * 0.02,
        field(3) * 0.01,
        field(2) * 0.02,
        torch.tensor([0.75, 1.25], dtype=torch.double),
    )
    fixed = torch.zeros_like(args[0], dtype=torch.bool)
    fixed[0, 0] = True
    fixed[1, 1, -1] = True
    direction = tuple(torch.randn(a.shape, generator=rng, dtype=a.dtype) for a in args)
    probe = field(2)

    def compute(dense):
        params = tuple(a.clone().requires_grad_() for a in args)
        load, c, shift, start, rest, values, spacing = params
        grid = GridDifferences(
            (0, 1), spacing=spacing, boundary=("clamp", "periodic"), scheme="forward"
        )
        if dense:
            u = _dense(grid, load, c, shift, start, rest, fixed, values)
        else:
            u = anisotropic_stvk_steps(
                grid,
                load,
                c,
                shift=shift,
                iters=2,
                cg_iters=2,
                x0=start,
                eigenstrain=rest,
                prescribed=fixed,
                values=values,
                checkpoint_every=checkpoint,
            )
        assert torch.equal(u[fixed], values[fixed])
        grad = torch.autograd.grad((u * probe).sum(), params, create_graph=True)
        curvature = torch.autograd.grad(grad, params, direction)
        return u, grad, curvature

    torch.testing.assert_close(compute(False), compute(True), atol=1e-9, rtol=1e-8)


@pytest.mark.usefixtures("compiler")
def test_unstressed_start_and_failure():
    grid = GridDifferences((0,), spacing=(1,), boundary=("periodic",), scheme="forward")
    load = torch.tensor([[1.0, -2.0, 0.0, 1.0]])
    c = torch.tensor([3.0])
    shift = torch.tensor(1.0)
    kw = dict(shift=shift, iters=1, cg_iters=2)
    first = anisotropic_stvk_steps(grid, load, c, **kw)
    linear = anisotropic_steps(grid, load.cfloat(), c, shift=shift, iters=2)
    torch.testing.assert_close(first, linear.real)
    with pytest.raises(ArithmeticError, match="curvature"):
        anisotropic_stvk_steps(grid, load, -c, **kw)
    with pytest.raises(ArithmeticError, match="residual"):
        anisotropic_stvk_steps(grid, load * 0, c, **kw)
    with pytest.raises(ValueError, match="positive shift"):
        anisotropic_stvk_steps(grid, load, c, shift=-shift, iters=1, cg_iters=1)
    with pytest.raises(ValueError, match="x0"):
        anisotropic_stvk_steps(grid, load, c, x0=load[0], **kw)


@pytest.mark.usefixtures("compiler")
def test_sitewise_recovery():
    grid = GridDifferences(
        (0, 1, 2), spacing=(1, 1, 1), boundary=("clamp",) * 3, scheme="forward"
    )
    rng = torch.Generator().manual_seed(287)
    shape = (2, 3, 2)
    goal = 0.01 * torch.randn(3, *shape, generator=rng, dtype=torch.double)
    goal.requires_grad_()
    c = goal.new_zeros(21, *shape)
    i, j = torch.triu_indices(6, 6)
    c[i == j] = 1 + torch.rand(6, *shape, dtype=c.dtype, generator=rng)
    rest = 0.005 * torch.randn(6, *shape, generator=rng, dtype=c.dtype)
    shift = goal.new_tensor(4)
    (internal,) = torch.autograd.grad(energy(grid, goal, c, rest), goal)
    load = internal + shift * goal.detach()
    got = anisotropic_stvk_steps(
        grid, load, c, eigenstrain=rest, shift=shift, iters=3, cg_iters=8
    )
    torch.testing.assert_close(got, goal, atol=1e-7, rtol=1e-6)
