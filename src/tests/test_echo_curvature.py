"""Mixed multi-echo MRI derivatives against explicit Fourier and Krylov systems."""

import pytest
import torch
from bench_echo_curvature import encoding_problem, phantom, products, reconstruction


def dense(args, mask, noise, mode):
    rate, times, water, field, maps, shift = args
    n = rate.shape[0]
    axis = torch.arange(n, dtype=rate.dtype) - n // 2
    fourier = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / n)
    matrix = torch.kron(fourier, fourier) / n
    sampled = matrix[mask.flatten()]
    a = (sampled * maps.reshape(len(maps), 1, -1)).flatten(0, 1)
    k = a.H @ a + shift * torch.eye(n * n, dtype=a.dtype)
    echoes = []
    residuals = []
    for t, eta in zip(times, noise, strict=True):
        signal = water * torch.exp((2j * torch.pi * field - rate) * t / 1000)
        data = a @ signal.flatten() + eta[:, mask].flatten()
        rhs = a.H @ data
        if mode == "implicit":
            x = torch.linalg.solve(k, rhs)
        else:
            basis = torch.stack((rhs, k @ rhs), dim=1)
            x = basis @ torch.linalg.solve(basis.H @ k @ basis, basis.H @ rhs)
        echoes.append(x)
        residuals.append((k @ x - rhs).norm() / rhs.norm())
    # Fit the intercept and rate as a two-column real least squares problem.
    design = torch.stack((torch.ones_like(times), -times / 1000), dim=1)
    samples = torch.stack(echoes).abs().log()
    fit = torch.linalg.solve(design.T @ design, design.T @ samples)
    estimate = fit[1].reshape_as(rate)
    return estimate, ((estimate - rate) / 25).square().mean(), torch.stack(residuals)


def double(x):
    return (
        x.detach()
        .to(torch.complex128 if x.is_complex() else torch.float64)
        .requires_grad_()
    )


@pytest.mark.parametrize("mode", ["two", "checkpoint", "implicit"])
def test_echo_curvature(mode):
    args, mask, noise, directions = phantom(6)
    ref = tuple(double(a) for a in args)
    estimate, loss, residuals = dense(ref, mask, noise.cdouble(), mode)
    if mode == "implicit":
        assert residuals.max() < 1e-12
    else:
        assert residuals.min() > 0.01
    g = torch.autograd.grad(loss, ref, create_graph=True)
    hv = torch.autograd.grad(
        g, ref, tuple(v.to(a) for v, a in zip(directions, ref, strict=True))
    )
    y, gradients, curvature = products(args, mask, noise, directions, mode)
    for result, expected in zip(
        (y, *gradients, *curvature), (estimate, *g, *hv), strict=True
    ):
        # Relative error per parameter block, including small time derivatives.
        assert (result - expected).norm() < 5e-4 * expected.norm()


@pytest.mark.parametrize("mode", ["two", "implicit"])
def test_mixed_echo_time_and_tissue(mode):
    args, mask, noise, directions = phantom(6)
    rate, times = args[:2]
    dr, dt = directions[:2]

    def objective(r):
        return reconstruction((r, *args[1:]), mask, noise, mode)[-1]

    gr, gt = torch.autograd.grad(objective(rate), (rate, times), create_graph=True)
    (mixed,) = torch.autograd.grad(gr, times, dr, retain_graph=True)
    (opposite,) = torch.autograd.grad(gt, rate, dt)
    left, right = mixed @ dt, (opposite * dr).sum()
    assert left.abs() > 1e-7
    torch.testing.assert_close(left, right, atol=1.0e-9, rtol=3e-4)

    def time_gradient(step):
        return torch.autograd.grad(objective(rate + step * dr), times)[0]

    errors = []
    for step in (0.25, 0.125, 0.0625, 0.03125):
        difference = (time_gradient(step) - time_gradient(-step)) / (2 * step)
        errors.append(((mixed - difference).norm() / mixed.norm()).item())
    assert min(errors[1:]) < min(0.01, errors[0] / 2)


def test_unrolled_approaches_implicit():
    args, mask, noise, directions = phantom(6)
    finite = products(args, mask, noise, directions, "ten")
    implicit = products(args, mask, noise, directions, "implicit")
    for mode in ("ten", "implicit"):
        x, _, _ = reconstruction(args, mask, noise, mode)
        with torch.no_grad():
            normal, rhs = encoding_problem(args, mask, noise)
            residual = normal(x) + args[-1] * x - rhs
            relative = residual.flatten(1).norm(dim=1) / rhs.flatten(1).norm(dim=1)
            assert relative.max() < 5e-6
    for blocks, reference in zip(finite[1:], implicit[1:], strict=True):
        for result, expected in zip(blocks, reference, strict=True):
            assert (result - expected).norm() < 0.01 * expected.norm()


def test_log_fit_rejects_coincident_echoes():
    args, mask, noise, _ = phantom(6)
    repeated = torch.full_like(args[1], 5.0, requires_grad=True)
    with pytest.raises(ValueError, match="distinct times"):
        reconstruction((args[0], repeated, *args[2:]), mask, noise, "two")


@pytest.mark.parametrize("mode", ["two", "implicit"])
def test_fixed_time_reconstruction(mode):
    args, mask, noise, directions = phantom(6)
    # Echo times are fixed. No parameter of the signal model is learned.
    rate, times, *other = args
    args = (rate, times.detach(), *other)
    ref = tuple(double(a) if a.requires_grad else a.double() for a in args)
    _, expected, _ = dense(ref, mask, noise.cdouble(), mode)
    _, _, loss = reconstruction(args, mask, noise, mode)
    (want,) = torch.autograd.grad(expected, ref[0], create_graph=True)
    (hv,) = torch.autograd.grad(want, ref[0], directions[0].double())
    (g,) = torch.autograd.grad(loss, rate, create_graph=True)
    (product,) = torch.autograd.grad(g, rate, directions[0])
    for result, target in ((g, want), (product, hv)):
        assert (result - target).norm() < 5e-4 * target.norm()
