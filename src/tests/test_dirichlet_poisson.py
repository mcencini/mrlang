"""Masked Dirichlet systems and harmonic background removal."""

import pytest
import torch
from mrlang._face_flux import dirichlet_poisson
from test_face_flux import gather
from test_stencil import compiler  # noqa: F401


def solve(active, load, values, weights, spacing, iters=140):
    return dirichlet_poisson(
        load,
        weights,
        spacing=spacing,
        active=active,
        values=values,
        iters=iters,
        tol=1e-11,
    )


@pytest.mark.usefixtures("compiler")
def test_weighted_derivatives():
    active = torch.ones(5, 6, dtype=torch.bool)
    active[1, 2] = False
    # Erode the mask independently, including the boundary of the hole.
    free = (
        torch.nn.functional.conv2d(
            active[None, None].float(),
            torch.tensor([[[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]]]),
            padding=1,
        )[0, 0]
        == 5
    )
    fixed = active & ~free
    gen = torch.Generator().manual_seed(287)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.double)

    def reference(load, values, weights, spacing):
        eye = torch.eye(load.numel(), dtype=load.dtype)
        cols = [
            gather(
                e.reshape_as(load),
                weights,
                spacing,
                (0, 1),
                ("closed", "closed"),
                active,
                False,
            )
            for e in eye
        ]
        A = torch.stack(cols, -1).reshape_as(eye)[free.flatten()]
        lift = torch.where(fixed, values, 0)
        x = torch.linalg.solve(A[:, free.flatten()], load[free] - A @ lift.flatten())
        return lift.masked_scatter(free, x)

    args = (
        rand(5, 6),
        rand(5, 6),
        rand(2, 5, 6).square() + 0.3,
        torch.tensor([0.75, 1.3], dtype=torch.double),
    )
    args[0][~free] = torch.nan
    args[1][~fixed] = torch.nan
    args[2][:, 1, 2] = torch.nan
    args = tuple(a.requires_grad_() for a in args)
    directions = tuple(rand(*a.shape) for a in args)

    def derivatives(x):
        g = torch.autograd.grad(x.square().sum(), args, create_graph=True)
        return g, torch.autograd.grad(g, args, directions)

    expected = reference(*args)
    result = solve(active, *args)
    torch.testing.assert_close(result, expected, atol=1e-10, rtol=0.0)
    target = derivatives(expected)
    torch.testing.assert_close(derivatives(result), target, atol=2e-9, rtol=1e-8)
    _, tangent = torch.func.jvp(lambda *a: solve(active, *a), args, directions)
    dot = sum((a * d).sum() for a, d in zip(target[0], directions, strict=True))
    torch.testing.assert_close(2 * (result * tangent).sum(), dot, atol=2e-9, rtol=1e-8)
    with pytest.raises(RuntimeError, match="residual"):
        solve(active, *args, iters=1)


@pytest.mark.usefixtures("compiler")
def test_masked_background():
    h = (1.0, 0.8, 1.25)
    x, y, z = torch.meshgrid(
        *(torch.arange(-5, 6, dtype=torch.double) * s for s in h), indexing="ij"
    )
    active = x.square() + y.square() + z.square() <= 16
    background = x * y + z + 0.5 * (x.square() - z.square())
    local = torch.exp(-x.square() - y.square() - z.square()) * (
        x.square() + y.square() + z.square() < 4
    )
    measured = torch.where(active, background + local, torch.nan)
    extension = solve(active, torch.zeros_like(x), measured, x.new_ones(3), h)
    recovered = torch.where(active, measured - extension, 0)
    torch.testing.assert_close(recovered, local, atol=2e-9, rtol=0.0)


@pytest.mark.usefixtures("compiler")
def test_harmonic_refinement():
    errors = []
    for n in (9, 17, 33):
        a = torch.linspace(-1.0, 1.0, n, dtype=torch.double)
        x, y = torch.meshgrid(a, a, indexing="ij")
        u = x**4 - 6 * x.square() * y.square() + y**4
        got = solve(
            torch.ones_like(u, dtype=torch.bool),
            torch.zeros_like(u),
            u,
            u.new_ones(2),
            (2 / (n - 1),) * 2,
        )
        errors.append(float((got - u).abs().max()))
    assert all(3.7 < a / b < 4.3 for a, b in zip(errors[:-1], errors[1:], strict=True))


@pytest.mark.usefixtures("compiler")
def test_disjoint_and_thin():
    active = torch.tensor([True, True, True, False, True, False, True, True, True])
    x = torch.arange(9, dtype=torch.double)
    got = solve(active, x * 0, x, x.new_ones(1), (1.0,))
    torch.testing.assert_close(got, torch.where(active, x, 0))
    with pytest.raises(ValueError, match="conductances"):
        solve(active, x * 0, x, x.new_zeros(1), (1.0,))
