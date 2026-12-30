"""Stress-free strain as a trainable source in shifted equilibrium."""

import pytest
import torch
from mrlang._elasticity import (
    anisotropic,
    anisotropic_equilibrium,
    elasticity,
    isotropic_equilibrium,
)
from test_anisotropic import reference
from test_elastic_equilibrium import data
from test_elastic_steps import grid
from test_prescribed_displacement import constrained
from test_stencil import compiler  # noqa: F401


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("isotropic", [False, True])
def test_eigenstrain_products(isotropic):
    gen = torch.Generator().manual_seed(693)
    b, stiffness, h, shift = data()
    d = torch.randn(b.shape, dtype=b.dtype, generator=gen)
    fixed = torch.zeros_like(b, dtype=torch.bool)
    fixed[0, 0] = True
    e = torch.randn(3, 2, 3, generator=gen, dtype=b.dtype)
    if isotropic:
        solve = isotropic_equilibrium
        material = (torch.rand(2, 3, generator=gen), torch.tensor(0.75))
    else:
        solve = anisotropic_equilibrium
        material = (stiffness,)
    args = (e, b, d, h, shift, *material)
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)
    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )

    def response(rest, load, values, spacing, s, *coeffs):
        return solve(
            grid(spacing),
            load,
            *coeffs,
            shift=s,
            iters=60,
            tol=5e-6,
            prescribed=fixed,
            values=values,
            return_reaction=True,
            eigenstrain=rest,
        )

    def loss(x, force):
        return (x + 0.3j * force).abs().square().mean()

    rest, load, values, spacing, s, *coeffs = ref
    if isotropic:
        lam, mu = coeffs
        z = torch.zeros_like(lam)
        diag = lam + 2 * mu
        c = torch.stack((diag, lam, z, diag, z, z + 2 * mu))
    else:
        (c,) = coeffs
    # Differentiate the independent energy at zero displacement to
    # recover the affine part of the unprojected internal force.
    origin = torch.zeros_like(load, requires_grad=True)
    energy = reference(grid(spacing), origin, c, rest)
    (offset,) = torch.autograd.grad(energy, origin, create_graph=True)
    y = constrained(
        reference, fixed, load - offset, values, spacing, s, c, reactions=True
    )
    want = torch.autograd.grad(loss(*y), ref, create_graph=True)
    curvature = torch.autograd.grad(
        want, ref, tuple(v.to(a) for a, v in zip(ref, directions, strict=True))
    )
    grad = torch.func.grad(
        lambda *v: loss(*response(*v)), argnums=tuple(range(len(args)))
    )
    g, hv = torch.func.jvp(grad, args, directions)
    u, reaction = response(*args)
    evaluate = elasticity if isotropic else anisotropic
    _, force = evaluate(grid(h), u, *material, eigenstrain=e)
    torch.testing.assert_close(force + shift * u - b, reaction, rtol=5e-4, atol=4e-5)
    for result, expected in zip(
        (u, reaction, *g, *hv), (*y, *want, *curvature), strict=True
    ):
        torch.testing.assert_close(result, expected.to(result), rtol=5e-4, atol=4e-5)


def test_invalid_eigenstrain():
    b, c, h, s = data()

    def solve(e):
        return anisotropic_equilibrium(
            grid(h), b, c, shift=s, iters=60, tol=5e-6, eigenstrain=e
        )

    with pytest.raises(TypeError, match="packed"):
        solve(b)
    with pytest.raises(ValueError, match="finite"):
        solve(torch.full((3, 2, 3), float("nan"), dtype=b.dtype))


@pytest.mark.usefixtures("compiler")
def test_compatible_strain_with_springs():
    # When the rest strain is exactly E d and the springs rest at d,
    # only the shift needs balancing, including on constrained sites.
    d, c, h, shift = data()
    geometry = grid(h)
    fixed = torch.zeros_like(d, dtype=torch.bool)
    fixed[0, 0] = True
    u, reaction = anisotropic_equilibrium(
        geometry,
        shift * d,
        c,
        shift=shift,
        iters=60,
        tol=5e-6,
        prescribed=fixed,
        values=d,
        return_reaction=True,
        springs=(torch.ones_like(d.real), d),
        eigenstrain=geometry.symmetric_gradient(d),
    )
    torch.testing.assert_close(u, d, rtol=2e-5, atol=1e-5)
    torch.testing.assert_close(reaction, torch.zeros_like(d), rtol=0, atol=3e-5)


def two_site(f, c, s, displacement):
    from mrlang._vector_differences import GridDifferences

    geometry = GridDifferences(
        (0,), spacing=(1.0,), boundary=("clamp",), scheme="forward"
    )
    fixed = torch.tensor([[True, False]])
    d = torch.tensor([[displacement, 0.0]], dtype=torch.complex64)
    b = torch.stack((s * d[0, 0], f.reshape(())))[None]
    return anisotropic_equilibrium(
        geometry,
        b,
        c,
        shift=s,
        iters=5,
        tol=5e-6,
        prescribed=fixed,
        values=d,
        eigenstrain=-d,
        return_reaction=True,
    )


@pytest.mark.usefixtures("compiler")
def test_large_compatible_lift_preserves_small_load():
    s = torch.tensor(1.0)

    def response(f, c):
        u, r = two_site(f, c, s, 2.0**28)
        return u[:, 1:], r[:, :1]

    def exact(f, c):
        x = f / (c[0] + s)
        return x, -c[0] * x

    args = torch.tensor([[1.0 + 0.5j]]), torch.tensor([2.0])
    torch.testing.assert_close(response(*args), exact(*args))

    def products(fn):
        def loss(*args):
            x, r = fn(*args)
            return (x + 0.2j * r).abs().square().sum()

        grad = torch.func.grad(loss, argnums=(0, 1))
        return torch.func.jvp(grad, args, tuple(torch.ones_like(a) for a in args))

    torch.testing.assert_close(products(response), products(exact))


@pytest.mark.usefixtures("compiler")
def test_scalar_observation_curvature():
    # Keep both observations zero-dimensional. The complex scalar
    # coefficient can promote a tangent inside the adjoint solve.
    def loss(f, c, s):
        u, r = two_site(f, c, s, 2.0)
        return (u[0, 1] + 0.2j * r[0, 0]).abs().square()

    def exact(f, c, s):
        x = f / (c[0] + s)
        return (x - 0.2j * c[0] * x).abs().square()

    args = torch.tensor(1.0 + 0.5j), torch.tensor([2.0]), torch.tensor(1.0)
    directions = tuple(torch.ones_like(a) for a in args)
    grad = torch.func.grad(loss, argnums=(0, 1, 2))
    g, hv = torch.func.jvp(grad, args, directions)
    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )
    want = torch.autograd.grad(exact(*ref), ref, create_graph=True)
    curvature = torch.autograd.grad(
        want, ref, tuple(d.to(a) for d, a in zip(directions, ref, strict=True))
    )
    for result, expected in zip((*g, *hv), (*want, *curvature), strict=True):
        torch.testing.assert_close(result, expected.to(result), atol=1e-5, rtol=1e-4)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("isotropic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_eigenstrain_energy_products(isotropic, dtype):
    from mrlang._vector_differences import GridDifferences

    def geometry(h):
        return GridDifferences(
            (2, 0, 1),
            spacing=h,
            boundary=("periodic", "zero", "clamp"),
            scheme="central",
        )

    gen = torch.Generator().manual_seed(700)
    shape = (2, 3, 3)
    u = torch.randn(3, *shape, generator=gen, dtype=dtype)
    rest = torch.randn(6, *shape, generator=gen, dtype=dtype)
    h = torch.tensor([1.5, 0.8, 1.0], dtype=torch.float64)
    if isotropic:
        evaluate = elasticity
        material = (torch.rand(shape, generator=gen, dtype=h.dtype), h.new_tensor(0.75))
    else:
        evaluate = anisotropic
        material = (torch.rand(21, *shape, generator=gen, dtype=h.dtype),)
    args = (u, rest, h, *material)
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)

    def energy(x, e, spacing, *coeffs):
        return evaluate(geometry(spacing), x, *coeffs, eigenstrain=e)[0]

    value, internal = evaluate(geometry(h), u, *material, eigenstrain=rest)
    gradients = torch.func.grad(energy, argnums=tuple(range(len(args))))
    g, hv = torch.func.jvp(gradients, args, directions)
    ref = tuple(a.detach().requires_grad_() for a in args)
    x, e, spacing, *coeffs = ref
    if isotropic:
        # Packed Lamé matrix equals 2 mu I plus lambda times the
        # outer product of the packed identity strain with itself.
        lam, mu = coeffs
        i, j = torch.triu_indices(6, 6)
        c = 2 * mu * (i == j)[:, None, None, None] + lam * (j < 3)[:, None, None, None]
    else:
        (c,) = coeffs
    expected = reference(geometry(spacing), x, c, e)
    want = torch.autograd.grad(expected, ref, create_graph=True)
    curvature = torch.autograd.grad(want, ref, directions)
    torch.testing.assert_close(
        (value, internal, g, hv), (expected, want[0], want, curvature)
    )
