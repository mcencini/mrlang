"""Mixed boundary checks independent of the generated stencil and face masks."""

import pytest
import torch
from mrlang._face_flux import mixed_poisson
from test_face_factor import dense
from test_stencil import compiler  # noqa:F401


def solve(active, boundary, load, weights, spacing, **data):
    return mixed_poisson(
        load,
        weights,
        active=active,
        boundary=boundary,
        spacing=spacing,
        iters=60,
        tol=1e-11,
        **data,
    )


def exposed_faces(active, prescribed):
    """Enumerate missing neighbours with horizontal periodicity."""
    ny, nx = active.shape
    missing = torch.zeros((2, 2, ny, nx), dtype=torch.bool)
    for i, j in (active & ~prescribed).nonzero().tolist():
        for side, sign in enumerate((-1, 1)):
            for axis, (a, b) in enumerate(((i + sign, j), (i, (j + sign) % nx))):
                missing[side, axis, i, j] = a < 0 or a >= ny or not active[a, b]
    return missing


@pytest.mark.usefixtures("compiler")
def test_mixed_derivatives():
    rng = torch.Generator().manual_seed(813)

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.double)

    mask = torch.ones(4, 5, dtype=torch.bool)
    mask[1, 0] = mask[2, 2] = False
    fixed = torch.zeros_like(mask)
    fixed[0, 2] = fixed[2, 1] = True
    free = mask & ~fixed
    exposed = exposed_faces(mask, fixed)
    data = torch.where(exposed, rand(2, 2, 4, 5), torch.nan)
    rate = torch.where(exposed, rand(2, 2, 4, 5).square() + 0.2, torch.nan)
    b = torch.where(free, rand(4, 5), torch.nan)
    values = torch.where(fixed, rand(4, 5), torch.nan)
    w = b.new_tensor([0.75, 1.3])
    h = b.new_tensor([1.2, 0.9])
    args = tuple(
        a.requires_grad_() for a in (b, values, w, h, rand(1, 2, 4, 5), data, rate)
    )
    directions = tuple(rand(*a.shape) for a in args)

    def reference(load, u, weight, spacing, B, g, r):
        A = dense(mask, weight, B, spacing, True)
        rhs = torch.where(free, load, 0)
        diag = torch.zeros_like(rhs)
        # Accumulate each side separately, including corners and holes.
        for side, k, i, j in exposed.nonzero().tolist():
            rhs[i, j] = rhs[i, j] + g[side, k, i, j] / spacing[k]
            diag[i, j] = diag[i, j] + r[side, k, i, j] / spacing[k]
        lift = torch.where(fixed, u, 0)
        rows = (A + torch.diag(diag.flatten()))[free.flatten()]
        y = torch.linalg.solve(
            rows[:, free.flatten()], rhs[free] - rows @ lift.flatten()
        )
        return lift.masked_scatter(free, y)

    def actual(load, u, weight, spacing, B, g, r):
        return solve(
            mask,
            ("closed", "periodic"),
            load,
            weight,
            spacing,
            prescribed=fixed,
            values=u,
            factor=B,
            flux=g,
            rate=r,
        )

    def products(result):
        g = torch.autograd.grad(result.square().sum(), args, create_graph=True)
        return result, g, torch.autograd.grad(g, args, directions)

    expected = products(reference(*args))
    result = products(actual(*args))
    torch.testing.assert_close(result, expected, rtol=1e-8, atol=2e-9)
    _, tangent = torch.func.jvp(actual, args, directions)
    lhs = 2 * (result[0] * tangent).sum()
    rhs = sum((g * d).sum() for g, d in zip(expected[1], directions, strict=True))
    torch.testing.assert_close(lhs, rhs, rtol=1e-8, atol=2e-9)
    assert not result[1][-1][~exposed].any()
    assert not result[0][~mask].any()


@pytest.mark.usefixtures("compiler")
def test_affine_solution():
    # A constant gradient fixes the sign and physical area/volume factors.
    h = torch.tensor([0.5, 1.4], dtype=torch.double)
    y, x = torch.meshgrid(
        torch.arange(4, dtype=h.dtype) * h[0],
        torch.arange(5, dtype=h.dtype) * h[1],
        indexing="ij",
    )
    u = 0.8 * y - 0.6 * x + 1.2
    w = h.new_tensor([1.7, 0.4])
    flux = h.new_tensor([[-0.8, 0.6], [0.8, -0.6]]) * w
    fixed = torch.zeros_like(u, dtype=torch.bool)
    fixed[0, 0] = True
    mask = torch.ones_like(fixed)
    got = solve(
        mask, ("closed", "closed"), u * 0, w, h, prescribed=fixed, values=u, flux=flux
    )
    torch.testing.assert_close(got, u, rtol=0.0, atol=2e-10)
    r = h.new_tensor([[0.0, 0.2], [0.75, 0.0]])
    given = flux[:, :, None, None] + r[:, :, None, None] * u
    got = solve(mask, ("closed", "closed"), u * 0, w, h, flux=given, rate=r)
    torch.testing.assert_close(got, u, rtol=0.0, atol=2e-10)


@pytest.mark.usefixtures("compiler")
def test_disjoint_and_seam():
    active = torch.tensor([True, False, True, False, True, True])
    b = torch.zeros(6, dtype=torch.double)

    def run(boundary, rate):
        return solve(
            active, (boundary,), b, b.new_ones(1), (1.0,), rate=rate, flux=rate * 3
        )

    r = b.new_zeros(2, 1, 6)
    r[1, 0, 0] = 1.0
    with pytest.raises(ValueError, match="unanchored"):
        run("periodic", r)
    r[0, 0, 2] = 2.0
    with pytest.raises(ValueError, match="unanchored"):
        run("closed", r)
    torch.testing.assert_close(run("periodic", r), 3 * active.double())
    with pytest.raises(ValueError, match="nonnegative"):
        run("periodic", -r)
    with pytest.raises(ValueError, match="unanchored"):
        run("periodic", 0 * r)
    with pytest.raises(ValueError, match="face data"):
        run("periodic", r[0])
