"""Higher derivatives of fixed-time CPU echo models."""

import math

import mrlang as mr
import pytest
import torch


@pytest.mark.parametrize("inverted", [False, True])
def test_fixed_time_echo_curvature(inverted):
    times = torch.tensor([0.004, 0.012, 0.021])
    inversions = torch.tensor([0.2, 0.6])
    fat = torch.tensor([0.9 + 0.1j, 0.1 - 0.8j, -0.5 + 0.3j])
    scale = {"field": 15.0, "R2": 25.0}
    shape = (2, 3)
    gen = torch.Generator().manual_seed(742)
    if inverted:
        model = mr.InversionMultiEcho(inversions, times, shape, fat=fat, scale=scale)
    else:
        basis = torch.randn(2, 3, generator=gen, dtype=torch.complex64)
        model = mr.MultiEcho(
            times, shape, fat=fat, decay="each", basis=basis, scale=scale
        )
    x = torch.randn(model.ishape, generator=gen, dtype=torch.complex64)
    x[: model.reals] = 0.5 + 0.1 * x[: model.reals].real
    dx = torch.randn(model.ishape, generator=gen, dtype=x.dtype)
    probe = torch.randn(model.oshape, generator=gen, dtype=x.dtype)

    def loss(y):
        return (y - probe).abs().square().mean()

    # Build the signal independently, vectorizing over times and inversions.
    point = x.cdouble().requires_grad_()
    t = times.double()[:, None, None]
    f = fat.cdouble()[:, None, None]
    if inverted:
        field, r2, r1, r1f, w, w0, a, a0 = point
        ti = inversions.double()[:, None, None, None]
        water = w - (w + w0) * torch.exp(-ti * r1.real)
        lipid = a - (a + a0) * torch.exp(-ti * r1f.real)
        signal = (water + f * lipid) * torch.exp(
            t * (2j * math.pi * 15 * field.real - 25 * r2.real)
        )
        expected = signal.flatten(0, 1)
    else:
        r2, r2f, field, water, lipid = point
        decay = water * torch.exp(-25 * r2.real * t) + f * lipid * torch.exp(
            -r2f.real * t
        )
        signal = decay * torch.exp(2j * math.pi * 15 * field.real * t)
        expected = torch.einsum("kt,tij->kij", basis.cdouble(), signal)
    (want,) = torch.autograd.grad(loss(expected), point, create_graph=True)
    (hv,) = torch.autograd.grad(want, point, dx.cdouble())
    x.requires_grad_()
    y = model(x)
    (g,) = torch.autograd.grad(loss(y), x, create_graph=True)
    (product,) = torch.autograd.grad(g, x, dx)
    # Direct evaluation and the reusable explicit linearization must
    # keep the same first-order convention for complex maps.
    tangent = torch.func.jvp(model, (x,), (dx,))[1]
    torch.testing.assert_close(tangent, model.linearize(x)(dx), rtol=3e-5, atol=2e-6)
    grad = torch.func.grad(lambda v: loss(model(v)))
    first, mixed = torch.func.jvp(grad, (x,), (dx,))
    for result, ref in (
        (y, expected),
        (g, want),
        (product, hv),
        (first, want),
        (mixed, hv),
    ):
        torch.testing.assert_close(result, ref.to(result), rtol=3e-5, atol=2e-6)


def test_echo_time_tangent_under_no_grad():
    shape = (2, 3)
    x = torch.ones(2, *shape, dtype=torch.complex64)
    times = torch.tensor([0.01, 0.02])
    dt = torch.tensor([0.002, -0.001])
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(times, dt)
        y = mr.MultiEcho(dual, shape, field=False)(x)
        signal, tangent = torch.autograd.forward_ad.unpack_dual(y)
        torch.testing.assert_close(tangent, -dt[:, None, None] * signal)
