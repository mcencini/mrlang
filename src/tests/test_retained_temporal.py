"""Retained public non-Cartesian normals across aliased parameter writes."""

import math

import mrlang as mr
import pytest
import torch


def dense(maps, trajectory, weights, basis):
    # Independent complex128 Fourier sum, last image coordinate first.
    h, w = maps.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h) - h // 2, torch.arange(w) - w // 2, indexing="ij"
    )
    coords = torch.stack((x.flatten().double() / w, y.flatten().double() / h))
    f = torch.exp(
        -2j * math.pi * (trajectory.flatten(0, -2).double() @ coords)
    ) / math.sqrt(h * w)
    v = (basis.cdouble()[..., None] * weights.cdouble()).flatten(1)
    return torch.einsum("cp,sp,rs->csrp", maps.cdouble().flatten(1), f, v).reshape(
        -1, len(v) * h * w
    )


@pytest.mark.parametrize("toeplitz", [False, True])
@pytest.mark.parametrize("shape", [(4, 6), (5, 7)])
@pytest.mark.parametrize("inference", [False, True])
def test_retained_temporal(toeplitz, shape, inference):
    gen = torch.Generator().manual_seed(412)

    def sample(*dims, real=False):
        return torch.randn(
            *dims, generator=gen, dtype=torch.float32 if real else torch.complex64
        )

    owners = [
        sample(2, *shape, 2),
        sample(3, 8, 2, 2, real=True),
        sample(3, 8, 2),
        sample(2, 3, 2),
    ]
    originals = [v.clone() for v in owners]
    args = [owner[..., 0] for owner in owners]
    with torch.inference_mode(inference):
        check_products(args, toeplitz, sample, owners, originals)


def check_products(args, toeplitz, sample, owners, originals):
    m, k, w, v = args
    op = mr.Sense(
        m,
        traj=k,
        weights=w,
        basis=v,
        toeplitz=toeplitz,
        tolerance=1e-6,
        upsampling=2,
        psf_tolerance=1e-6,
        psf_upsampling=2,
    )
    normal, product, adjoint = op.N, op.H @ op, op.H
    x, y = sample(*op.ishape), sample(*op.oshape)
    last = None
    for stage in ("original", "weights", "basis", "trajectory", "maps", "restore"):
        if stage == "restore":
            for owner, original in zip(owners, originals, strict=True):
                owner.copy_(original)
        elif stage != "original":
            index = ("maps", "trajectory", "weights", "basis").index(stage)
            owners[index].select(-1, 0)[0].mul_(0.5)
        a = dense(*args)
        expected = (a.mH @ (a @ x.flatten().cdouble())).reshape_as(x)
        if last is not None:
            assert not torch.allclose(expected, last)
        last = expected
        for name, call, arg, want in [
            ("N", normal, x, expected),
            ("product", product, x, expected),
            ("adjoint", adjoint, y, (a.mH @ y.flatten().cdouble()).reshape_as(x)),
            ("forward", op, x, (a @ x.flatten().cdouble()).reshape_as(y)),
        ]:
            before = arg.clone()
            got = call(arg).cdouble()
            assert torch.equal(arg, before)
            rel = (got - want).norm() / want.norm()
            assert rel < 2e-5, (stage, name, rel)
        if torch.is_grad_enabled():
            cot = sample(*x.shape)
            want = (a.mH @ (a @ cot.flatten().cdouble())).reshape_as(x)
            for call in (normal, product):
                image = x.detach().requires_grad_()
                (grad,) = torch.autograd.grad(call(image), image, cot)
                rel = (grad.cdouble() - want).norm() / want.norm()
                assert rel < 2e-5, (stage, "image VJP", rel)
