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
    image = _shifted.solve(f @ mask, b, method="auto", lam=0.5)
    assert image.method == "diagonal"
    torch.testing.assert_close(image.x, b / (mask.weights.square() + 0.5))
    for unsupported in (
        a @ mr.Diagonal(b),
        mr.Sampling(torch.ones(4, 8), shape, storage=torch.bfloat16) @ f,
    ):
        with pytest.raises((TypeError, ValueError)):
            _shifted.solve(unsupported, b, method="auto", lam=0.5)


@pytest.mark.parametrize("inverse", [False, True])
def test_fully_sampled_coils_against_dense(inverse):
    shape = (2, 5)
    gen = torch.Generator().manual_seed(259)
    maps = torch.randn((3, 5), dtype=torch.complex64, generator=gen)
    maps[:, 2] = 0
    coils = mr.Coils(maps, shape)
    f = mr.FFT(coils.oshape, axes=-1, centred=False)
    a = (f.H if inverse else f) @ coils
    b = torch.randn(shape, dtype=torch.complex64, generator=gen)
    result = _shifted.solve(a, b, method="auto", lam=0.5)
    assert result.method == "diagonal" and "output FFT" in result.reason
    transform = torch.fft.ifft if inverse else torch.fft.fft
    dense = transform(torch.diag_embed(maps.cdouble()), dim=1, norm="ortho").flatten(
        0, 1
    )
    want = torch.linalg.solve(dense.mH @ dense + 0.5 * torch.eye(5), b.cdouble().mT).mT
    torch.testing.assert_close(result.x, want.cfloat(), rtol=3e-6, atol=2e-6)
    r = a.H(a(result.x)) + 0.5 * result.x - b
    assert result.residual == pytest.approx(
        float(r.cdouble().norm() / b.cdouble().norm())
    )
    pinned = _shifted.solve(a, b, method="auto", lam=0.5, precond=mr.Identity(shape))
    assert pinned.method == "cg" and pinned.preconditioner == "Identity"
    torch.testing.assert_close(pinned.x, result.x, rtol=1e-5, atol=1e-5)


def test_output_fft_preserves_mix_blocks():
    weights = torch.tensor([[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]])
    mix = mr.Mix(weights, (3,))
    a = mr.FFT(mix.oshape, axes=0) @ mix
    b = torch.tensor([2 + 1j, 1, -1])
    result = _shifted.solve(a, b, method="direct", lam=1.0)
    assert result.method == "mix" and "output FFT" in result.reason
    system = weights.double().T @ weights.double() + torch.eye(3)
    torch.testing.assert_close(
        result.x, torch.linalg.solve(system.cdouble(), b.cdouble()).cfloat()
    )


def test_output_fft_never_cancels_through_sampling_or_bypasses_map_guards():
    b = torch.ones(8, dtype=torch.complex64)
    maps = torch.ones(2, 8, dtype=torch.complex64)
    maps[0, 1] = 1j
    f = mr.FFT(maps.shape, axes=-1)
    mask = mr.Sampling(torch.arange(8).float() % 2, maps.shape)
    for a in (
        mask @ f @ mr.Coils(maps, b.shape),
        f @ mr.Coils(maps, b.shape, storage=torch.bfloat16),
        f @ mr.Coils(maps.clone().requires_grad_(), b.shape),
    ):
        with pytest.raises(ValueError):
            _shifted.solve(a, b, method="auto", lam=0.5)


@pytest.mark.parametrize("inverse", [False, True])
def test_constant_fourier_magnitude_can_vary_per_coil_and_frame(inverse):
    shape = (2, 4)
    gen = torch.Generator().manual_seed(259)
    maps = torch.randn((3, 4), dtype=torch.complex64, generator=gen)
    coils = mr.Coils(maps, shape)
    f = mr.FFT(coils.oshape, axes=-1, centred=False, inverse=inverse)
    gains = torch.tensor([[2.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
    weights = gains[..., None] * torch.tensor([1.0, -1.0, -1.0, 1.0])
    a = mr.Diagonal(weights) @ f @ coils
    b = torch.randn(shape, dtype=torch.complex64, generator=gen)
    result = _shifted.solve(a, b, method="auto", lam=0.5)
    assert result.method == "diagonal" and "constant-magnitude" in result.reason
    transform = torch.fft.ifft if inverse else torch.fft.fft
    dense = transform(torch.diag_embed(maps.cdouble()), dim=1, norm="ortho")
    for frame in range(2):
        matrix = (weights[:, frame, :, None] * dense).flatten(0, 1)
        want = torch.linalg.solve(
            matrix.mH @ matrix + 0.5 * torch.eye(4), b[frame].cdouble()
        )
        torch.testing.assert_close(result.x[frame], want.cfloat(), rtol=3e-6, atol=2e-6)
    pinned = _shifted.solve(a, b, method="auto", lam=0.5, iters=30)
    assert pinned.method == "cg"
    torch.testing.assert_close(pinned.x, result.x, rtol=1e-5, atol=1e-5)


def test_weighted_coil_guards_check_every_fft_axis_exactly():
    b = torch.ones(2, 4, dtype=torch.complex64)
    maps = torch.ones(2, 2, 4)
    maps[1, 0, 0] = -1
    coils = mr.Coils(maps, b.shape)
    f = mr.FFT(coils.oshape, axes=(-2, -1))
    w = torch.ones(b.shape)
    for pos in [(0, 1), (1, 0)]:
        near = w.clone()
        near[pos] += torch.finfo(w.dtype).eps
        a = mr.Sampling(near, coils.oshape) @ f @ coils
        with pytest.raises(ValueError, match="varying magnitude"):
            _shifted.solve(a, b, method="auto", lam=0.5)
    for mask in (
        mr.Diagonal(w.cfloat().requires_grad_(), coils.oshape),
        mr.Sampling(w.clone().requires_grad_(), coils.oshape),
        mr.Sampling(w, coils.oshape, storage=torch.bfloat16),
        mr.Diagonal(w * torch.inf, coils.oshape),
    ):
        with pytest.raises(ValueError):
            _shifted.solve(mask @ f @ coils, b, method="direct", lam=0.5)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_partial_sampling_against_dense(inverse, split):
    shape = (3, 5)
    gen = torch.Generator().manual_seed(259)
    # Maps vary along the fully sampled axis, weights along the other.
    maps = torch.randn((2, 3 if split else 1, 1), dtype=torch.complex64, generator=gen)
    weights = torch.tensor([[1.0, 0.0, -1.0, 0.0, 0.0], [0.0, 2.0, 1.0, 0.0, 1.0]])[
        :, None
    ]
    if not split:
        weights = weights * torch.tensor([1.0, 0.0, 1.0])[:, None]
    coils = mr.Coils(maps, shape)
    f = mr.FFT(coils.oshape, axes=(1, 2), inverse=inverse)
    a = mr.Sampling(weights, coils.oshape) @ f @ coils
    b = torch.randn(shape, dtype=torch.complex64, generator=gen)
    result = _shifted.solve(a, b, method="auto", lam=0.5)
    assert result.method == "fft_diagonal" and "constant coil" in result.reason
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    basis = torch.eye(b.numel(), dtype=torch.complex128).reshape(-1, 1, *shape)
    dims = (-2, -1)
    raw = torch.fft.ifftshift(basis * maps, dim=dims)
    encoded = torch.fft.fftshift(transform(raw, dim=dims, norm="ortho"), dim=dims)
    dense = (weights * encoded).flatten(1).mT
    want = torch.linalg.solve(
        dense.mH @ dense + 0.5 * torch.eye(b.numel()), b.cdouble().flatten()
    )
    torch.testing.assert_close(
        result.x, want.cfloat().view(shape), rtol=3e-6, atol=2e-6
    )

    if split and not inverse:
        pinned = _shifted.solve(a, b, method="auto", lam=0.5, iters=50)
        assert pinned.method == "cg"
        torch.testing.assert_close(pinned.x, result.x, rtol=2e-5, atol=2e-5)


def test_coil_axis_cannot_move_to_input():
    b = torch.ones(4, dtype=torch.complex64)
    coils = mr.Coils(torch.ones(2, 4), b.shape)
    f = mr.FFT(coils.oshape, axes=0)
    weights = mr.Diagonal(torch.tensor([[0.0], [1.0]]), coils.oshape)
    with pytest.raises(ValueError, match="coil axis"):
        _shifted.solve(weights @ f @ coils, b, method="auto", lam=0.5)


@pytest.mark.parametrize("partial", [False, True])
def test_complex_coil_weights_against_dense(partial):
    shape = (4,)
    gen = torch.Generator().manual_seed(259)
    maps = torch.randn((2, 1 if partial else 4), dtype=torch.complex64, generator=gen)
    weights = torch.tensor([[3 + 4j, -5j, -4 + 3j, 5], [1j, 1, -1, -1j]])
    if partial:
        weights[:, 1] = 0
        weights[0, 3] = 2 - 1j
    coils = mr.Coils(maps, shape)
    f = mr.FFT(coils.oshape, axes=-1, centred=False)
    a = mr.Diagonal(weights) @ f @ coils
    b = torch.randn(shape, dtype=torch.complex64, generator=gen)
    result = _shifted.solve(a, b, method="auto", lam=1.0)
    assert result.method == ("fft_diagonal" if partial else "diagonal")
    pinned = _shifted.solve(a, b, method="auto", lam=1.0, iters=50)
    assert pinned.method == "cg" and pinned.residual <= 1e-5
    basis = torch.eye(4, dtype=torch.complex128)
    dense = (
        weights[..., None] * torch.fft.fft(maps[..., None] * basis, dim=1, norm="ortho")
    ).flatten(0, 1)
    want = torch.linalg.solve(dense.mH @ dense + torch.eye(4), b.cdouble())
    torch.testing.assert_close(result.x, want.cfloat(), rtol=3e-6, atol=2e-6)


def test_complex_weights_do_not_hide_variation_in_rounded_magnitude():
    maps = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    coils = mr.Coils(maps, (2,))
    f = mr.FFT(coils.oshape, axes=-1)
    w = torch.tensor([1 + 0j, 1 + 2**-40 * 1j])
    assert w.cdouble().abs().unique().numel() == 1
    with pytest.raises(ValueError, match="varying magnitude"):
        _shifted.solve(
            mr.Diagonal(w, coils.oshape) @ f @ coils, w, method="auto", lam=1.0
        )


def test_complex_power_across_chunks():
    z = torch.full((257, 257), 3 + 4j, dtype=torch.complex64)
    z[-1, -1] = -5j
    ref = z[:, :1].expand_as(z)
    assert _shifted._equal_power(z, ref)
    z[-1, -1] = 2**-40 - 5j
    assert not _shifted._equal_power(z, ref)


def test_recheck_fourier_cancellation_after_source_changes():
    coils = mr.Coils(torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]]), (4,))
    f = mr.FFT(coils.oshape, axes=-1, centred=False)
    source = torch.ones(4, 2).T
    a = mr.Diagonal(source) @ f @ coils
    b = torch.ones(4, dtype=torch.complex64)
    initial = _shifted.solve(a, b, method="auto", lam=0.5)
    source[0, 1] = 2
    with pytest.raises(ValueError, match="varying magnitude"):
        _shifted.solve(a, b, method="auto", lam=0.5)
    source[0, 1] = 1
    restored = _shifted.solve(a, b, method="auto", lam=0.5)
    torch.testing.assert_close(restored.x, initial.x)
