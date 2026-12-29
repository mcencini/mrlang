"""Finite-strain residual and tangent against differentiated scalar sums."""

import pytest
import torch
from mrlang._elasticity import elasticity
from mrlang._finite_strain import neo_hookean, stvk
from mrlang._vector_differences import GridDifferences
from test_differences import direct
from test_stencil import compiler  # noqa: F401


def energy_reference(grid, u, lam, mu, model):
    n = len(grid.axes)
    g = [
        [direct(v, (a,), grid.spacing, grid.boundary, grid.scheme) for a in grid.axes]
        for v in u
    ]
    if model is neo_hookean:
        f = [[g[i][j] + int(i == j) for j in range(n)] for i in range(n)]
        if n == 2:
            det = f[0][0] * f[1][1] - f[0][1] * f[1][0]
        else:
            det = sum(
                f[0][i] * (f[1][j] * f[2][k] - f[1][k] * f[2][j])
                for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
            )
        norm = sum(v.square() for row in f for v in row)
        return (mu * ((norm - n) / 2 - det.log()) + lam * det.log().square() / 2).sum()
    trace = norm = 0
    for i in range(n):
        for j in range(n):
            quadratic = sum(row[i] * row[j] for row in g)
            e = (g[i][j] + g[j][i] + quadratic) / 2
            norm = norm + e.square()
            if i == j:
                trace = trace + e
    return (lam * trace.square() / 2 + mu * norm).sum()


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("axes", [(-1, 0), (1, 2, 0)])
@pytest.mark.parametrize("model", [stvk, neo_hookean])
def test_residual_and_tangent(axes, model):
    gen = torch.Generator().manual_seed(287)
    shape = (3, 4, 3)
    h = torch.tensor([0.75, 1.5, 1.1], dtype=torch.float64, requires_grad=True)
    grid = GridDifferences(
        axes, spacing=h, boundary=("clamp", "zero", "periodic"), scheme="forward"
    )
    u = (
        0.1 * torch.randn(len(axes), *shape, generator=gen, dtype=h.dtype)
    ).requires_grad_()
    v = torch.randn(u.shape, generator=gen, dtype=h.dtype)
    w = torch.randn(u.shape, generator=gen, dtype=h.dtype)
    lam, mu = (
        torch.rand(size, generator=gen, dtype=h.dtype, requires_grad=True)
        for size in ((shape, ()) if len(axes) == 2 else ((), shape))
    )
    args = (u, lam, mu, h)
    energy, r, kv = model(grid, u, lam, mu, direction=v)
    ref = energy_reference(grid, u, lam, mu, model)
    torch.testing.assert_close(energy, ref)
    want = torch.autograd.grad(ref, args, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(energy, args, retain_graph=True), want
    )
    torch.testing.assert_close(r, want[0])
    deriv = torch.autograd.grad(want[0], args, v, create_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(r, args, v, retain_graph=True), deriv
    )
    torch.testing.assert_close(kv, deriv[0])
    torch.testing.assert_close(
        torch.autograd.grad(kv, args, w), torch.autograd.grad(deriv[0], args, w)
    )
    _, _, kw = model(grid, u, lam, mu, direction=w)
    torch.testing.assert_close((kv * w).sum(), (kw * v).sum())
    # At zero strain the tangent recovers linear elasticity.
    zero = torch.zeros_like(u)
    _, r0, k0 = model(grid, zero, lam, mu, direction=v)
    torch.testing.assert_close(r0, zero)
    torch.testing.assert_close(k0, elasticity(grid, v, lam, mu)[1])


@pytest.mark.usefixtures("compiler")
def test_finite_rotation():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("clamp",) * 2, scheme="forward"
    )
    x, y = torch.meshgrid(torch.arange(4.0), torch.arange(5.0), indexing="ij")
    # Rotate by 90 degrees. Evaluate only where both forward edges exist.
    u = torch.stack((-y - x, x - y))
    material = ((x < 3) & (y < 4)).float()
    energy, r, tangent = stvk(grid, u, material, material)
    assert tangent is None
    assert energy == 0
    torch.testing.assert_close(r, torch.zeros_like(u))
    assert elasticity(grid, u, material, material)[0] > 0


def test_invalid_displacement():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("zero",) * 2, scheme="forward"
    )
    u = torch.zeros(2, 3, 4)
    c = torch.ones(())
    with pytest.raises(TypeError, match="real"):
        stvk(grid, u.cdouble(), c, c)
    with pytest.raises(ValueError, match="direction"):
        stvk(grid, u, c, c, direction=u[0])
    with pytest.raises(ValueError, match="grid-shaped"):
        stvk(grid, u, torch.ones(3, 1), c)


@pytest.mark.usefixtures("compiler")
def test_compression_domain():
    grid = GridDifferences(
        (0, 1), spacing=(1, 1), boundary=("clamp",) * 2, scheme="forward"
    )
    x = torch.arange(3.0).expand(4, 3)
    c = torch.ones(())

    def compress(scale):
        return neo_hookean(
            grid, torch.stack((torch.zeros_like(x), (scale - 1) * x)), c, c
        )

    # Last column has identity gradient. Other sites have determinant scale.
    energy, residual, tangent = compress(0.5)
    assert tangent is None
    assert torch.isfinite(residual).all()
    assert compress(0.01)[0] > energy > 0
    for scale in (0.0, -0.5, float("nan")):
        with pytest.raises(ValueError, match="positive determinant"):
            compress(scale)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("model", [stvk, neo_hookean])
def test_mixed_products_at_distinct_deformations(model):
    gen = torch.Generator().manual_seed(294)
    h = torch.tensor([[0.75, 1.5], [1.25, 0.9]], dtype=torch.float64)
    u = 0.05 * torch.randn(2, 2, 3, 4, generator=gen, dtype=h.dtype)
    lam = torch.rand(2, 3, 4, generator=gen, dtype=h.dtype)
    mu = torch.tensor([0.75, 1.25], dtype=h.dtype)
    inputs = (u, lam, mu, h)
    directions = tuple(
        torch.randn(x.shape, generator=gen, dtype=h.dtype) for x in inputs
    )

    def grid(spacing):
        return GridDifferences(
            (1, 0), spacing=spacing, boundary=("clamp", "periodic"), scheme="forward"
        )

    def energy(x, first_lame, shear, spacing):
        return model(grid(spacing), x, first_lame, shear)[0]

    gradient = torch.func.grad(energy, argnums=(0, 1, 2, 3))

    def product(args, vector):
        return torch.func.jvp(gradient, args, vector)[1]

    got = torch.vmap(product)(inputs, directions)
    for i, vector in enumerate(zip(*directions, strict=True)):
        args = tuple(a[i].requires_grad_() for a in inputs)
        ref = energy_reference(grid(args[-1]), *args[:-1], model)
        grad = torch.autograd.grad(ref, args, create_graph=True)
        expected = torch.autograd.grad(grad, args, vector)
        torch.testing.assert_close(tuple(g[i] for g in got), expected)


@pytest.mark.usefixtures("compiler")
def test_mapped_domain_checks_include_every_batch():
    def energy(u, h):
        grid = GridDifferences(
            (0, 1), spacing=h, boundary=("clamp",) * 2, scheme="forward"
        )
        zero = u.new_zeros(())
        return neo_hookean(grid, u, zero, zero)[0]

    mapped = torch.vmap(torch.vmap(torch.func.grad(energy)))
    u = torch.zeros(2, 2, 2, 2, 3)
    h = torch.ones(2, 2, 2)
    torch.testing.assert_close(mapped(u, h), u)
    h[1, 0, 1] = 0
    with pytest.raises(ValueError, match="positive finite spacing"):
        mapped(u, h)
    h.fill_(1)
    u[0, 1, 1] = -torch.arange(3.0)
    with pytest.raises(ValueError, match="positive determinant"):
        mapped(u, h)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("model", [stvk, neo_hookean])
def test_gradient_of_directional_stiffness(model):
    gen = torch.Generator().manual_seed(294)
    h = torch.tensor([1.5, 0.75], dtype=torch.float64)
    u = 0.05 * torch.randn(2, 3, 4, generator=gen, dtype=h.dtype)
    lam = torch.rand(3, 4, generator=gen, dtype=h.dtype)
    mu = torch.tensor(0.75, dtype=h.dtype)
    args = (u, lam, mu, h)
    v, w = (torch.randn(u.shape, generator=gen, dtype=h.dtype) for _ in range(2))

    def grid(spacing):
        return GridDifferences(
            (1, 0), spacing=spacing, boundary=("clamp", "periodic"), scheme="forward"
        )

    def stiffness(x, a, b, spacing):
        def energy(z):
            return model(grid(spacing), z, a, b)[0]

        def slope(z):
            return torch.func.jvp(energy, (z,), (v,))[1]

        return torch.func.jvp(slope, (x,), (w,))[1]

    got = torch.func.grad(stiffness, argnums=(0, 1, 2, 3))(*args)
    ref = tuple(t.clone().requires_grad_() for t in args)
    value = energy_reference(grid(ref[-1]), *ref[:-1], model)
    grad = torch.autograd.grad(value, ref[0], create_graph=True)[0]
    hv = torch.autograd.grad(grad, ref[0], v, create_graph=True)[0]
    want = torch.autograd.grad(hv, ref, w)
    torch.testing.assert_close(got, want)
