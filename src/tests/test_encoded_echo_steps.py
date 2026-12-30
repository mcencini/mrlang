"""Finite encoded echo fits against explicit real Jacobians and DFTs."""

import mrlang as mr
import pytest
import torch


def _dense(y, x0, times, maps, weights, lam):
    n = maps.size(-1)
    axis = torch.arange(n, dtype=times.dtype) - n // 2
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / n)
    dft = torch.kron(f, f) / n

    def pack(z):
        return torch.view_as_real(z).flatten()

    def unpack(v):
        return torch.view_as_complex(v.view(*x0.shape, 2))

    def predict(v):
        rate, water = unpack(v)
        echoes = water * torch.exp(-25 * times[:, None, None] * rate.real)
        images = echoes[:, None] * maps
        samples = images.flatten(-2) @ dft.T
        return pack(samples.view_as(y) * weights)

    start = v = pack(x0)
    for _ in range(2):
        j = torch.autograd.functional.jacobian(
            predict, v, create_graph=True, vectorize=True
        )
        rhs = j.T @ (pack(y) - predict(v)) - lam * (v - start)
        k = j.T @ j + lam * torch.eye(v.numel(), dtype=v.dtype)
        basis = torch.stack((rhs, k @ rhs), dim=1)
        d = basis @ torch.linalg.solve(basis.T @ k @ basis, basis.T @ rhs)
        assert (k @ d - rhs).norm() > 1e-4 * rhs.norm()
        v = v + d
    return unpack(v)


@pytest.mark.parametrize("checkpoint", [None, 1])
def test_weighted_encoded_fit(checkpoint):
    gen = torch.Generator().manual_seed(294)

    def image(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=gen)

    # Odd extents exercise both centering phases of the complex DFT.
    x0 = image(2, 3, 3)
    x0[0] = 0.5 + 0.1 * x0[0].real
    times = torch.tensor([0.005, 0.014, 0.028])
    maps = image(2, 3, 3)
    weights = torch.tensor([[0.85, 0.0, 0.5], [1.0, 0.7, 0.4], [0.0, 0.9, 0.25]])
    y = image(3, 2, 3, 3)
    inputs = y, x0, times, maps, weights, torch.tensor(0.7)
    directions = tuple(
        torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in inputs
    )
    directions[2].mul_(0.005)

    def products(fit, args):
        for a in args:
            a.requires_grad_()
        z = fit(*args)
        g = torch.autograd.grad(
            torch.view_as_real(z - 0.25).square().mean(), args, create_graph=True
        )
        hv = torch.autograd.grad(
            g, args, tuple(d.to(a) for a, d in zip(args, directions, strict=True))
        )
        return (z, *g, *hv)

    def fit(y, x0, times, maps, weights, lam):
        model = mr.MultiEcho(times, (3, 3), field=False, scale={"R2": 25.0})
        return mr.gauss_newton_steps(
            model,
            y,
            x0,
            lam=lam,
            iters=2,
            cg_iters=2,
            checkpoint_every=checkpoint,
            encoding=mr.Sense(maps, mask=weights),
        )

    expected = products(
        _dense, tuple(a.cdouble() if a.is_complex() else a.double() for a in inputs)
    )
    actual = products(fit, inputs)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=2e-5)
    with torch.no_grad():
        torch.testing.assert_close(fit(*inputs), actual[0], rtol=2e-5, atol=2e-6)


def test_full_encoding_and_guards():
    model = mr.MultiEcho([0.005, 0.015, 0.025], (4, 4), field=False, scale={"R2": 25.0})
    x0 = model.initial(R2=15, water=1.0)
    # A full unitary FFT with normalized maps preserves the image-domain fit.
    maps = torch.tensor([0.6, 0.8j])[:, None, None].expand(2, 4, 4).contiguous()
    encoding = mr.Sense(maps)
    echoes = torch.randn(
        model.oshape, dtype=x0.dtype, generator=torch.Generator().manual_seed(751)
    )
    data = encoding(echoes)

    def fit(op, y=data):
        return mr.gauss_newton_steps(
            model, y, x0, encoding=op, iters=2, cg_iters=2, lam=0.5
        )

    torch.testing.assert_close(fit(encoding), fit(None, echoes), rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="shape"):
        fit(encoding, data.transpose(0, 1))
    with pytest.raises(ValueError, match="one spatial echo"):
        fit(mr.Sense(maps, image_shape=model.oshape))
    with pytest.raises(TypeError, match="single-precision"):
        fit(mr.Sense(maps, storage=torch.bfloat16))
    with pytest.raises(NotImplementedError, match="Cartesian Sense"):
        fit(mr.Identity((4, 4)))
    with pytest.raises(NotImplementedError, match="reverse mode"):
        torch.func.jvp(lambda y: fit(encoding, y), (data,), (data,))
