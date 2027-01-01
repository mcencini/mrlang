"""Finite encoded echo fits against explicit real Jacobians and DFTs."""

import pytest
import torch

import mrlang as mr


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
def test_weighted_encoded_fit(checkpoint, derivative_device):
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

    def products(fit, args, *, tangent=False):
        for a in args:
            a.requires_grad_()
        z = fit(*args)
        shifted = tuple(d.to(a) for a, d in zip(args, directions, strict=True))
        if tangent:
            # Transpose the dense solution pullback for an independent JVP.
            probe = torch.zeros_like(z, requires_grad=True)
            pull = torch.autograd.grad(z, args, probe, create_graph=True)
            (dz,) = torch.autograd.grad(pull, probe, shifted, retain_graph=True)
        g = torch.autograd.grad(
            torch.view_as_real(z - 0.25).square().mean(), args, create_graph=True
        )
        hv = torch.autograd.grad(g, args, shifted)
        out = (z, *g, *hv)
        return (out, dz) if tangent else out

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

    expected, want_dz = products(
        _dense,
        tuple(a.cdouble() if a.is_complex() else a.double() for a in inputs),
        tangent=True,
    )
    inputs = tuple(t.to(derivative_device) for t in inputs)
    directions = tuple(t.to(derivative_device) for t in directions)
    actual = products(fit, inputs)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=2e-5)
    if checkpoint is None:
        _check_forward(fit, inputs, directions, expected, want_dz)
    else:
        with (
            torch.autograd.forward_ad.dual_level(),
            pytest.raises(NotImplementedError, match="reverse mode"),
        ):
            fit(*inputs)
        with pytest.raises(NotImplementedError, match="reverse mode"):
            torch.func.jvp(fit, inputs, directions)
    with torch.no_grad():
        torch.testing.assert_close(fit(*inputs), actual[0], rtol=2e-5, atol=2e-6)


def _check_forward(fit, inputs, directions, expected, want_dz):
    fw = torch.autograd.forward_ad
    for record in (True, False):
        with torch.set_grad_enabled(record), fw.dual_level():
            duals = tuple(
                fw.make_dual(a, d) for a, d in zip(inputs, directions, strict=True)
            )
            z = fit(*duals)
            point, dz = fw.unpack_dual(z)
            torch.testing.assert_close(
                point, expected[0].to(point), rtol=5e-4, atol=2e-5
            )
            torch.testing.assert_close(dz, want_dz.to(dz), rtol=5e-4, atol=2e-5)
            if record:
                loss = torch.view_as_real(z - 0.25).square().mean()
                first = torch.autograd.grad(
                    fw.unpack_dual(loss).tangent, inputs, retain_graph=True
                )
                second = tuple(
                    fw.unpack_dual(v).tangent for v in torch.autograd.grad(loss, duals)
                )
                for result in (first, second):
                    for got, want in zip(result, expected[-len(inputs) :], strict=True):
                        torch.testing.assert_close(
                            got, want.to(got), rtol=5e-4, atol=2e-5
                        )
            else:
                assert not dz.requires_grad

    def loss(*args):
        return torch.view_as_real(fit(*args) - 0.25).square().mean()

    argnums = tuple(range(len(inputs)))
    grad = torch.func.grad(loss, argnums=argnums)
    g, hv = torch.func.jvp(grad, inputs, directions)
    for got, want in zip((*g, *hv), expected[1:], strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=2e-5)

    def slope(*args):
        return torch.func.jvp(loss, args, directions)[1]

    mixed = torch.func.grad(slope, argnums=argnums)(*inputs)
    for got, want in zip(mixed, expected[-len(inputs) :], strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=2e-5)
    with torch.no_grad():
        _, dz = torch.func.jvp(fit, inputs, directions)
        torch.testing.assert_close(dz, want_dz.to(dz), rtol=5e-4, atol=2e-5)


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
    _, encoded = torch.func.jvp(lambda y: fit(encoding, y), (data,), (data,))
    _, direct = torch.func.jvp(lambda y: fit(None, y), (echoes,), (echoes,))
    torch.testing.assert_close(encoded, direct, rtol=5e-5, atol=3e-6)
