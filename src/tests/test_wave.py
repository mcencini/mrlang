"""Wave encoding keeps the phase of its two gradients apart, and a mask as one value a
readout."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _wave

ENCODES, NX, READOUT, COILS = (6, 8), 10, 30, 3


def given():
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(COILS, *ENCODES, NX, dtype=torch.complex64, generator=g)
    psf = mr.wave_psf(READOUT, ENCODES, 4.0, 18000.0, 3, 2.0, 0.1, offset=(0.3, -0.2))
    mask = (torch.rand(*ENCODES, 1, generator=g) < 0.6).float()
    return maps, psf, mask, torch.randn(ENCODES + (NX,), dtype=maps.dtype, generator=g)


def turned(v, axes):
    v = torch.fft.fftn(torch.fft.ifftshift(v, axes), dim=axes, norm="ortho")
    return torch.fft.fftshift(v, axes)


@pytest.mark.parametrize("masked", ["no", "alike", "written out", "varying"])
@pytest.mark.parametrize("phase", ["wave", "any"])
def test_wave_is_its_definition(masked, phase):
    maps, psf, mask, x = given()
    if phase == "any":
        psf = torch.exp(1j * torch.rand(psf.shape))
    if masked == "written out":
        mask = mask.expand(*ENCODES, READOUT).contiguous()
    elif masked == "varying":
        mask = (torch.rand(*ENCODES, READOUT) < 0.6).float()
    A = mr.Wave(maps, READOUT, psf, mask=None if masked == "no" else mask)
    apart = phase == "wave" and masked != "varying"
    held = [f for f in A._factors() if type(f) in (mr.Diagonal, mr.Sampling)]
    sizes = [math.prod(f.weights.shape) for f in held]
    if apart:
        assert sizes[-2:] == [ENCODES[0] * READOUT, ENCODES[1] * READOUT]
        assert sizes[:-2] == ([] if masked == "no" else [math.prod(ENCODES)])
    else:
        assert set(sizes) == {math.prod(ENCODES) * READOUT}
    try:
        y = A(x)
        back = A.N(x)
    except mr.MissingKernel:
        pytest.skip("the kernels of this form are not built yet")
    pad = READOUT // 2 - NX // 2
    want = torch.nn.functional.pad(maps * x, (pad, READOUT - NX - pad))
    want = turned(turned(want, (3,)) * psf, (1, 2)) * (1 if masked == "no" else mask)
    assert (y - want).norm() < 1e-6 * want.norm()
    assert (back - A.H(want)).norm() < 1e-6 * back.norm()


def test_a_phase_is_two_factors_or_is_not():
    _, psf, _, _ = given()
    z, y = _wave._factors(psf)
    assert z.shape == (ENCODES[0], 1, READOUT) and y.shape == (1, ENCODES[1], READOUT)
    assert (z * y - psf).abs().max() < 2e-6
    off = psf.clone()
    off[3, 4, 5] *= 1.001
    assert _wave._factors(off) is None
    assert _wave._factors(torch.zeros_like(psf)) is None


def test_segments_have_the_phase_written_out():
    maps, psf, mask, x = given()
    A = mr.Wave(maps, READOUT, psf, mask=mask)
    kinds = [type(f).__name__ for f in _wave.written_out(A._factors())]
    assert kinds == ["Sampling", "FFT", "Diagonal", "FFT", "Pad", "Coils"]
    whole = _wave.written_out(A._factors())[2]
    assert (whole.weights - psf).abs().max() < 2e-6
    b = torch.randn(3, READOUT, dtype=torch.complex64)
    c = torch.randn(3, *x.shape, dtype=torch.complex64)
    try:
        one = mr.Segmented(A, b, c, form="basis")
        chains = mr.Segmented(A, b, c, form="chains")
        assert (one(x) - chains(x)).norm() < 1e-6 * chains(x).norm()
    except mr.MissingKernel:
        pytest.skip("the kernels of this form are not built yet")


def test_the_gradient_by_the_phase_is_that_of_every_value():
    """Two factors in its place would give only its edges one."""
    g = torch.Generator().manual_seed(0)
    z, y, x, wide = 4, 6, 8, 16
    maps = torch.randn(2, z, y, x, dtype=torch.complex64, generator=g)
    image = torch.randn(z, y, x, dtype=torch.complex64, generator=g)
    t = torch.randn(2, z, y, wide, dtype=torch.complex64, generator=g)
    psf = mr.wave_psf(wide, (z, y), 4.0, 18000.0, 8, 5.0, 0.1)

    def gradient(forward):
        leaf = psf.clone().requires_grad_()
        (forward(leaf) * t.conj()).real.sum().backward()
        return leaf.grad

    def turned(v, axes):
        v = torch.fft.fftn(torch.fft.ifftshift(v, axes), dim=axes, norm="ortho")
        return torch.fft.fftshift(v, axes)

    at = wide // 2 - x // 2
    lines = turned(torch.nn.functional.pad(maps * image, (at, wide - x - at)), (3,))
    want = gradient(lambda p: turned(lines * p, (1, 2)))
    got = gradient(lambda p: mr.Wave(maps, wide, p)(image))
    assert (got - want).norm() / want.norm() < 1e-5
