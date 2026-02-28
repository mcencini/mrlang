"""mrlang linop tests."""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

from mrlang.linop import FFT, iFFT, Wavelet, Sense


class TestFFT:
    """Tests for the FFT linear operator."""

    def test_fft_unitarity(self):
        """FFT should be unitary: F^H F x = x."""
        shape = (8, 8)
        fft = FFT(shape)
        x = np.random.randn(*shape).astype(np.complex64) + 1j * np.random.randn(*shape).astype(np.complex64)
        y = fft.forward(x)
        z = fft.adjoint(y)
        np.testing.assert_allclose(z, x, atol=1e-5)

    def test_fft_adjoint_consistency(self):
        """Adjoint test: <Ax, y> == <x, A^H y>."""
        shape = (8, 8)
        fft = FFT(shape)
        x = np.random.randn(*shape).astype(np.complex64)
        y = np.random.randn(*shape).astype(np.complex64)

        Ax = fft.forward(x)
        AHy = fft.adjoint(y)

        lhs = np.vdot(Ax, y)
        rhs = np.vdot(x, AHy)
        np.testing.assert_allclose(lhs, rhs, atol=1e-4)

    def test_fft_axes(self):
        """FFT with specific axes should only transform those axes."""
        shape = (4, 8)
        fft = FFT(shape, axes=(1,))
        x = np.random.randn(*shape).astype(np.complex64)
        y = fft.forward(x)
        z = fft.adjoint(y)
        np.testing.assert_allclose(z, x, atol=1e-5)

    def test_fft_shapes(self):
        """FFT should preserve input/output shapes."""
        shape = (4, 4, 4)
        fft = FFT(shape)
        assert fft.ishape == shape
        assert fft.oshape == shape


class TestiFFT:
    """Tests for the inverse FFT linear operator."""

    def test_ifft_unitarity(self):
        """iFFT should be unitary."""
        shape = (8, 8)
        ifft = iFFT(shape)
        x = np.random.randn(*shape).astype(np.complex64) + 1j * np.random.randn(*shape).astype(np.complex64)
        y = ifft.forward(x)
        z = ifft.adjoint(y)
        np.testing.assert_allclose(z, x, atol=1e-5)

    def test_fft_ifft_inverse(self):
        """FFT and iFFT should be inverses of each other."""
        shape = (8, 8)
        fft = FFT(shape)
        ifft = iFFT(shape)
        x = np.random.randn(*shape).astype(np.complex64)
        # F^{-1}(F(x)) == x (up to scaling)
        y = fft.forward(x)
        z = ifft.forward(y)
        np.testing.assert_allclose(z, x, atol=1e-5)


class TestWavelet:
    """Tests for the Wavelet linear operator."""

    def test_wavelet_unitarity(self):
        """Haar wavelet should be unitary: W^H W x = x."""
        shape = (8, 8)
        wav = Wavelet(shape)
        x = np.random.randn(*shape).astype(np.complex64)
        y = wav.forward(x)
        z = wav.adjoint(y)
        np.testing.assert_allclose(z, x, atol=1e-5)

    def test_wavelet_adjoint_consistency(self):
        """Adjoint test for Wavelet."""
        shape = (8, 8)
        wav = Wavelet(shape)
        x = np.random.randn(*shape).astype(np.complex64)
        y = np.random.randn(*shape).astype(np.complex64)

        Wx = wav.forward(x)
        WHy = wav.adjoint(y)

        lhs = np.vdot(Wx, y)
        rhs = np.vdot(x, WHy)
        np.testing.assert_allclose(lhs, rhs, atol=1e-4)

    def test_wavelet_preserves_shape(self):
        """Wavelet should preserve shape."""
        shape = (16, 16)
        wav = Wavelet(shape)
        x = np.random.randn(*shape).astype(np.complex64)
        y = wav.forward(x)
        assert y.shape == shape


class TestSense:
    """Tests for the SENSE encoding operator."""

    def test_sense_adjoint_consistency(self):
        """Adjoint test for SENSE."""
        ncoils, nx, ny = 4, 8, 8
        sens_maps = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        sense = Sense(sens_maps)

        x = np.random.randn(nx, ny).astype(np.complex64)
        y = np.random.randn(ncoils, nx, ny).astype(np.complex64)

        Ax = sense.forward(x)
        AHy = sense.adjoint(y)

        lhs = np.vdot(Ax, y)
        rhs = np.vdot(x, AHy)
        np.testing.assert_allclose(lhs, rhs, atol=1e-3)

    def test_sense_shapes(self):
        """SENSE should have correct input/output shapes."""
        ncoils, nx, ny = 4, 8, 8
        sens_maps = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        sense = Sense(sens_maps)
        assert sense.ishape == (nx, ny)
        assert sense.oshape == (ncoils, nx, ny)
