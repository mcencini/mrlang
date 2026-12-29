"""Original residual and independent dense controls for the direct reduction."""

import mrlang as mr
import pytest
import torch
from mrlang._diagonal import shifted


@pytest.mark.parametrize("kind", [mr.Diagonal, mr.Sampling, mr.Multiply])
def test_direct_diagonal_against_dense_and_original(kind):
    w = torch.tensor([[-2.0], [0.0], [0.5]])
    if kind is not mr.Sampling:
        w = w * (1 + 2j)
    shape = (2, 3, 4)
    a = kind(w, shape)
    b = torch.randn(
        shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(259)
    )
    lam = 0.125
    x = shifted(a, b.conj(), lam=lam)
    dense = torch.diag(w.expand(shape).reshape(-1).to(torch.complex128))
    system = dense.mH @ dense + lam * torch.eye(b.numel())
    exact = torch.linalg.solve(system, b.conj().to(dense).flatten())
    torch.testing.assert_close(x.flatten(), exact.to(b), rtol=2e-6, atol=1e-7)
    for result in (a.H(a(x)), a.N(x)):
        assert (result + lam * x - b.conj()).norm() <= 2e-6 * b.norm()


def test_mask_zero_keeps_the_shift_and_broadcast_weights_stay_compact():
    a = mr.Sampling(torch.tensor([[0.0], [-1.0]]), (2, 8))
    b = torch.ones(2, 8)
    x = shifted(a, b, lam=0.25)
    torch.testing.assert_close(x[0], b[0] / 0.25)
    torch.testing.assert_close(x[1], b[1] / 1.25)
    assert a._spread._full is None


def test_reject_coupling_live_or_rounded_inputs():
    w = torch.ones(4, 4, dtype=torch.complex64)
    for unsupported in (
        mr.FFT(w.shape, axes=(0, 1)),
        mr.Multiply(w, (4,)),
        mr.Diagonal(w) @ mr.FFT(w.shape, axes=(0, 1)),
    ):
        with pytest.raises(TypeError):
            shifted(unsupported, w, lam=1.0)
    for unsupported in (
        mr.Diagonal(w, storage=torch.bfloat16),
        mr.Diagonal(w).rounded(),
        mr.Diagonal(w.clone().requires_grad_()),
    ):
        with pytest.raises(ValueError):
            shifted(unsupported, w, lam=1.0)
    for b in (w[None], w.real.double(), w.clone().requires_grad_()):
        with pytest.raises(ValueError):
            shifted(mr.Diagonal(w), b, lam=1.0)


def test_invalid_shifts_and_numerical_range():
    w = torch.zeros(4)
    for lam in (0, -1, 1e-40, 1e40, float("nan"), float("inf"), torch.tensor(1.0)):
        with pytest.raises(ValueError, match="shift"):
            shifted(mr.Diagonal(w), w, lam=lam)
    for d, b, lam in [
        (1e30, 1, 1.0),
        (0, 100, 1e-37),
        (1e17, 1e-20, 1.0),
        (1, float("nan"), 1.0),
    ]:
        with pytest.raises(FloatingPointError):
            shifted(mr.Diagonal(w + d), w + b, lam=lam)


@pytest.mark.parametrize(
    "maps_shape", [(1, 3, 4), (3, 3, 4), (3, 2, 3, 4), (3, 2, 1, 4)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_direct_coils_against_stacked_matrix_and_operators(maps_shape, dtype):
    gen = torch.Generator().manual_seed(289)
    shape = (2, 3, 4)
    w = torch.randn(maps_shape, generator=gen, dtype=dtype)
    w[..., 0] = 0
    a = mr.Coils(w, shape)
    b = torch.randn(shape, generator=gen, dtype=torch.complex64)
    lam = 0.25
    x = shifted(a, b, lam=lam)
    # Stack the individual coil matrices, including shared maps over frames.
    dense = torch.cat([torch.diag(m.expand(shape).flatten()) for m in w]).to(
        torch.complex128
    )
    exact = torch.linalg.solve(
        dense.mH @ dense + lam * torch.eye(b.numel()), b.flatten().to(dense)
    )
    torch.testing.assert_close(x.flatten(), exact.to(b), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(x[..., 0], b[..., 0] / lam)
    for result in (a.H(a(x)), a.N(x)):
        assert (result + lam * x - b).norm() <= 2e-6 * b.norm()


def test_coil_reduction_keeps_shared_axes_compact_and_counts_identical_coils():
    w = torch.tensor([[[1.0, 2.0]]]).expand(3, 1, 2)
    a = mr.Coils(w, (4, 5, 2))
    b = torch.ones(a.ishape)
    x = shifted(a, b, lam=1.0)
    torch.testing.assert_close(x, b / torch.tensor([4.0, 13.0]))
    assert a._spread._full is None


def test_coil_reduction_rejects_live_rounded_and_invalid_maps():
    maps = torch.ones(3, 4, 4, dtype=torch.complex64)
    b = maps[0]
    for a in (
        mr.Coils(maps.clone().requires_grad_(), b.shape),
        mr.Coils(maps, b.shape, storage=torch.bfloat16),
        mr.Coils(maps[:0], b.shape),
    ):
        with pytest.raises(ValueError):
            shifted(a, b, lam=0.25)
    for value in (1.2e19, float("nan")):
        with pytest.raises(FloatingPointError):
            shifted(mr.Coils(maps * value, b.shape), b, lam=0.25)
