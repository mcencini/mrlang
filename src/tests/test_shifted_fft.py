"""Private shifted solver in unitary Fourier coordinates."""

import mrlang as mr
import pytest
import torch
from mrlang import _shifted


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("centre", [False, True])
def test_weighted_cartesian_against_dense(inverse, centre):
    shape = (3, 5)
    gen = torch.Generator().manual_seed(259)
    b = torch.randn(shape, dtype=torch.complex64, generator=gen)
    d = torch.tensor([1 + 1j, 0, -0.5j, 1, 0])
    f = mr.FFT(shape, axes=-1, centred=centre, inverse=inverse)
    a = mr.Diagonal(d, shape) @ f
    answer = _shifted.solve(a, b, method="auto", lam=0.25)
    assert answer.method == "fft_diagonal"
    # Independent DFT with zero frequency at the appropriate index.
    k = torch.arange(5, dtype=torch.float64) - (2 if centre else 0)
    fourier = (
        torch.exp((2j if inverse else -2j) * torch.pi * torch.outer(k, k) / 5) / 5**0.5
    )
    dense = d[:, None] * fourier
    system = dense.mH @ dense + 0.25 * torch.eye(5)
    want = torch.linalg.solve(system, b.cdouble().mT).mT
    torch.testing.assert_close(answer.x, want.cfloat(), rtol=3e-6, atol=2e-6)
    assert answer.residual < 1e-5


def test_mix_and_fourier_need_not_commute():
    shape = (4,)
    f = mr.FFT(shape, axes=0, centred=False)
    w = torch.tensor([[1.0, 2.0, 3.0, 1.0], [-1.0, 2.0, 0.0, 1.0]])
    a = mr.Mix(w, shape) @ f
    b = torch.tensor([2 + 1j, 1, -1, 1j])
    answer = _shifted.solve(a, b, method="direct", lam=1.0)
    assert answer.method == "fft_mix"
    dense = w.cdouble() @ torch.fft.fft(
        torch.eye(4, dtype=torch.complex128), norm="ortho"
    )
    want = torch.linalg.solve(dense.mH @ dense + torch.eye(4), b.cdouble())
    torch.testing.assert_close(answer.x, want.cfloat(), rtol=3e-6, atol=2e-6)


def test_sampling_preserves_cg_lock_and_refuses_unrecognized_products():
    shape = (4, 8)
    f = mr.FFT(shape, axes=(0, 1))
    mask = mr.Sampling(torch.arange(8).float() % 2, shape)
    b = torch.randn(
        shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(259)
    )
    a = mask @ f
    direct = _shifted.solve(a, b, method="auto", lam=0.5)
    pinned = _shifted.solve(a, b, method="cg", lam=0.5)
    assert direct.method == "fft_diagonal" and pinned.method == "cg"
    torch.testing.assert_close(direct.x, pinned.x, rtol=3e-6, atol=2e-6)
    for unsupported in (
        f @ mask,
        a @ mr.Diagonal(b),
        mr.Sampling(torch.ones(4, 8), shape, storage=torch.bfloat16) @ f,
    ):
        with pytest.raises((TypeError, ValueError)):
            _shifted.solve(unsupported, b, method="auto", lam=0.5)
