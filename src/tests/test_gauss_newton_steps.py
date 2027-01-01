"""Finite nonlinear fits against dense real-coordinate Krylov projections."""

import mrlang as mr
import pytest
import torch


def _model(times, inverted=False):
    if inverted:
        return mr.InversionMultiEcho(
            times.new_tensor([0.25, 0.75]),
            times,
            (2, 2),
            field=False,
            scale={"R2": 25.0},
        )
    # Complex projection keeps the matching native comparison in single
    # precision. Without it _approximate can store bfloat16 derivatives.
    return mr.MultiEcho(
        times,
        (2, 2),
        field=False,
        basis=torch.eye(3, dtype=torch.complex64, device=times.device),
        scale={"R2": 25.0},
    )


def _dense(y, x0, lam, times, inverted):
    def pack(z):
        return torch.view_as_real(z).flatten()

    def unpack(v):
        return torch.view_as_complex(v.view(*x0.shape, 2))

    def signal(v):
        if inverted:
            rate, recovery, steady, initial = unpack(v)
            ti = v.new_tensor([0.25, 0.75])[:, None, None, None]
            signal = steady - (steady + initial) * torch.exp(-ti * recovery.real)
            echoes = signal * torch.exp(-25 * times[:, None, None] * rate.real)
            return pack(echoes)
        rate, water = unpack(v)
        return pack(water * torch.exp(-25 * times[:, None, None] * rate.real))

    start = v = pack(x0)
    for _ in range(2):
        j = torch.autograd.functional.jacobian(signal, v, create_graph=True)
        rhs = j.T @ (pack(y) - signal(v)) - lam * (v - start)
        a = j.T @ j + lam * torch.eye(v.numel(), dtype=v.dtype)
        basis = torch.stack((rhs, a @ rhs), dim=1)
        d = basis @ torch.linalg.solve(basis.T @ a @ basis, basis.T @ rhs)
        assert (a @ d - rhs).norm() > 1e-4 * rhs.norm()
        v = v + d
    return unpack(v)


@pytest.mark.parametrize("checkpoint", [None, 1])
@pytest.mark.parametrize("inverted", [False, True])
def test_mixed_fit_curvature(checkpoint, inverted, derivative_device):
    device = derivative_device
    gen = torch.Generator().manual_seed(294)
    times = torch.tensor([0.005, 0.014, 0.028])
    model = _model(times, inverted)
    x0 = torch.randn(model.ishape, generator=gen, dtype=torch.complex64)
    x0[: model.reals] = 0.6 + 0.1 * x0[: model.reals].real
    y = torch.randn(model.oshape, generator=gen, dtype=x0.dtype)
    args = y, x0, torch.tensor(0.3), times
    directions = tuple(torch.randn(a.shape, generator=gen, dtype=a.dtype) for a in args)
    directions[-1].mul_(0.005)

    def products(fit, inputs):
        for a in inputs:
            a.requires_grad_()
        result = fit(*inputs)
        loss = torch.view_as_real(result - 0.25).square().mean()
        g = torch.autograd.grad(loss, inputs, create_graph=True)
        hv = torch.autograd.grad(
            g, inputs, tuple(d.to(a) for d, a in zip(directions, inputs, strict=True))
        )
        return (result, *g, *hv)

    def fit(y, x, l2, t):
        return mr.gauss_newton_steps(
            _model(t, inverted),
            y,
            x,
            iters=2,
            cg_iters=2,
            lam=l2,
            checkpoint_every=checkpoint,
        )

    expected = products(
        lambda *values: _dense(*values, inverted),
        tuple(a.cdouble() if a.is_complex() else a.double() for a in args),
    )
    args = tuple(a.to(device) for a in args)
    directions = tuple(d.to(device) for d in directions)
    actual = products(fit, args)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=3e-5)
    if checkpoint is None:

        def loss(*args):
            return torch.view_as_real(fit(*args) - 0.25).square().mean()

        grad = torch.func.grad(loss, argnums=(0, 1, 2, 3))
        first, mixed = torch.func.jvp(grad, args, directions)
        for got, want in zip((*first, *mixed), expected[1:], strict=True):
            torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=3e-5)
        fw = torch.autograd.forward_ad
        with torch.no_grad(), fw.dual_level():
            duals = tuple(
                fw.make_dual(a, d) for a, d in zip(args, directions, strict=True)
            )
            product = fw.unpack_dual(loss(*duals)).tangent
            want = sum(
                (g.to(device).conj() * d).real.sum()
                for g, d in zip(expected[1:5], directions, strict=True)
            )
            torch.testing.assert_close(product, want.float(), rtol=5e-4, atol=3e-5)
    with torch.no_grad():
        torch.testing.assert_close(fit(*args), actual[0])
        if not inverted:
            direct = mr.gauss_newton(
                _model(args[-1]),
                args[0],
                args[1],
                iters=2,
                cg_iters=2,
                lam=0.3,
                damping=0,
            )
            torch.testing.assert_close(direct, actual[0], rtol=2e-5, atol=2e-6)


def test_finite_fit_contract(derivative_device):
    times = torch.tensor([0.01, 0.02], device=derivative_device)
    model = mr.MultiEcho(times, (2, 2))
    x0 = model.initial(water=1)
    y = model(x0)
    settings = dict(iters=1, cg_iters=1, lam=0.1)
    solve = mr.gauss_newton_steps
    with pytest.raises(ArithmeticError, match="residual"):
        solve(model, y, x0, **settings)
    with pytest.raises(ValueError, match="shape"):
        solve(model, y[:1], x0, **settings)
    with pytest.raises(TypeError, match="complex64"):
        solve(model, y, x0.real, **settings)
    with pytest.raises(NotImplementedError, match="unsmoothed"):
        solve(mr.MultiEcho(times, (2, 2), smooth=(1.0, 2.0)), y, x0, **settings)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="no_grad"):
        solve(model, y, x0, **settings)
    for value in (
        0,
        -1.0,
        float("inf"),
        torch.tensor(1e-60, dtype=torch.float64, device=derivative_device),
        times.new_ones(1),
    ):
        with pytest.raises(ValueError, match="lam"):
            solve(model, y, x0, **(settings | {"lam": value}))
    for key in ("iters", "cg_iters", "checkpoint_every"):
        with pytest.raises(ValueError, match="positive integer"):
            solve(model, y, x0, **(settings | {key: False}))


@pytest.mark.parametrize("mutated", ["times", "penalty", "data", "start"])
def test_checkpoint_rejects_mutation(derivative_device, mutated):
    device = derivative_device
    times = torch.tensor([0.005, 0.014, 0.028], device=device)
    model = _model(times)
    start = model.initial(water=1)
    data = model(start).mul(1.05).requires_grad_()
    penalty = torch.tensor(0.1, dtype=torch.float64, device=device)
    result = mr.gauss_newton_steps(
        model, data, start, iters=2, cg_iters=1, lam=penalty, checkpoint_every=1
    )
    with torch.no_grad():
        {"times": times, "penalty": penalty, "data": data, "start": start}[
            mutated
        ].add_(0.1)
    with pytest.raises(RuntimeError, match="changed after forward"):
        result.real.sum().backward()
