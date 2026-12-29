"""Covariances of small random reconstructions with coil maps from data, against
matrices in double precision: the maps from the same samples as the image, whose noise
then counts twice, or from a scan of their own.

A few run here, ``MRLANG_CALIBRATIONS=100:160`` takes fresh ones."""

import os
import random

import mrlang as mr
import pytest
import torch
from mrlang._runtime import moments_library
from mrlang.uncertainty import Noisy, _Sensitivity, covariance

FIRST, LAST = map(int, os.environ.get("MRLANG_CALIBRATIONS", "0:6").split(":"))
PLANE = (-2, -1)


def _transform(x, inverse=False):
    way = torch.fft.ifftn if inverse else torch.fft.fftn
    x = way(torch.fft.ifftshift(x, PLANE), dim=PLANE, norm="ortho")
    return torch.fft.fftshift(x, PLANE)


def _maps(low):
    """Coil maps from smooth images of the coils."""
    images = _transform(low, inverse=True)
    return images / (images.abs().square().sum(0) + 0.05).sqrt()


def _in_numbers(j):
    """The gradient of some numbers, with real and imaginary parts apart."""
    return torch.view_as_real(j.reshape(len(j), -1).resolve_conj()).reshape(len(j), -1)


@pytest.mark.skipif(moments_library("cpu") is None, reason="needs the moments module")
@pytest.mark.parametrize("seed", range(FIRST, LAST))
def test_coil_maps_from_data_have_noise_too(seed):
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    coils, lam, own_scan = r.randint(2, 4), r.choice([0.05, 0.2]), seed % 2
    n = r.choice([5, 6, 8]), r.choice([4, 6, 7])
    size = n[0] * n[1]

    def cplx(*shape):
        return torch.randn(shape, dtype=torch.complex128, generator=g)

    bell = [torch.exp(-(((torch.arange(m) - m // 2) / 1.5) ** 2)) for m in n]
    window = bell[0][:, None] * bell[1]
    mask = (torch.rand(n[1], generator=g) < 0.6).double()
    mask[n[1] // 2] = 1
    mask = mask.expand(n)
    data = [cplx(coils, *n) for _ in range(1 + own_scan)]
    std, weights = (0.1, 0.3)[: len(data)], cplx(3, *n)

    def program(*given):
        s = _maps(window * given[-1])
        A = mr.Sense(s, mask=mask.float())
        y = given[0] * mask.float()
        x = mr.cg(A.N, A.H(y), lam=lam, iters=200, tol=1e-7)
        return tuple((w.to(x.dtype) * x).sum().real for w in weights)

    def in_matrices(*given):
        s = _maps(window * given[-1])
        one = torch.eye(size, dtype=torch.complex128).reshape(size, 1, *n)
        A = (mask * _transform(s * one)).reshape(size, -1).T
        right = A.mH @ (given[0] * mask).flatten()
        x = torch.linalg.solve(A.mH @ A + lam * torch.eye(size), right)
        return (weights.reshape(3, -1) * x).sum(1).real

    J = torch.autograd.functional.jacobian(in_matrices, tuple(data))
    J = [_in_numbers(j) for j in J]
    want = sum(s**2 * j @ j.T for j, s in zip(J, std, strict=True))
    single = [d.to(torch.complex64) for d in data]
    noisy = [Noisy(d, s) for d, s in zip(single, std, strict=True)]
    found = covariance(program, *noisy, joint=True, space=0, check=False)
    got = [[float(found.between(a, b)) for b in range(3)] for a in range(3)]
    got = torch.tensor(got, dtype=torch.float64)
    assert (got - want).abs().max() < 2e-5 * want.abs().max()

    along = [cplx(*d.shape).to(torch.complex64) for d in data]
    moved = [_in_numbers(v[None].to(torch.complex128))[0] for v in along]
    want = sum(j @ v for j, v in zip(J, moved, strict=True))
    got = torch.stack(_Sensitivity(program, noisy).forth(along)).double()
    assert (got - want).abs().max() < 2e-5 * want.abs().max()
