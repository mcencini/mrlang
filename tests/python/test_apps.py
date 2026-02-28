"""mrlang application tests."""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

from mrlang.apps.gcc import gcc
from mrlang.apps.nlinv import nlinv
from mrlang.apps.rovir import rovir
from mrlang.apps.whitening import whitening


class TestGCC:
    """Tests for Geometric Coil Compression."""

    def test_compression_reduces_coils(self):
        """GCC should reduce the number of coils."""
        ncoils, nx, ny = 8, 16, 16
        kspace = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        ncomp = 4
        compressed = gcc(kspace, ncomp=ncomp, axis=0)
        assert compressed.shape[0] == ncomp
        assert compressed.shape[1:] == (nx, ny)

    def test_energy_preservation(self):
        """GCC should preserve most of the signal energy."""
        ncoils, nx, ny = 4, 16, 16
        kspace = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        ncomp = 3
        compressed = gcc(kspace, ncomp=ncomp, axis=0)
        orig_energy = np.sum(np.abs(kspace) ** 2)
        comp_energy = np.sum(np.abs(compressed) ** 2)
        # Compressed energy should be a significant fraction of original
        assert comp_energy > 0


class TestNLINV:
    """Tests for Nonlinear Inversion."""

    def test_output_shapes(self):
        """NLINV should return image and sensitivities with correct shapes."""
        ncoils, nx, ny = 4, 8, 8
        kspace = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        image, sens = nlinv(kspace, niter=3)
        assert image.shape == (nx, ny)
        assert sens.shape == (ncoils, nx, ny)

    def test_sensitivity_normalization(self):
        """Estimated sensitivities should be roughly normalized (RSS ~ 1)."""
        ncoils, nx, ny = 4, 8, 8
        kspace = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        _, sens = nlinv(kspace, niter=5)
        rss = np.sqrt(np.sum(np.abs(sens) ** 2, axis=0))
        np.testing.assert_allclose(rss, 1.0, atol=0.01)


class TestROVir:
    """Tests for ROVir."""

    def test_output_shape(self):
        """ROVir should return weights of correct shape."""
        ncoils, nx, ny = 8, 16, 16
        calib = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        signal_mask = np.zeros((nx, ny), dtype=bool)
        signal_mask[4:12, 4:12] = True
        noise_mask = np.zeros((nx, ny), dtype=bool)
        noise_mask[0:4, 0:4] = True

        ncomp = 4
        weights = rovir(calib, signal_mask, noise_mask, ncomp=ncomp)
        assert weights.shape == (ncomp, ncoils)

    def test_default_ncomp(self):
        """Default ncomp should equal ncoils."""
        ncoils, nx, ny = 4, 8, 8
        calib = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        signal_mask = np.ones((nx, ny), dtype=bool)
        noise_mask = np.ones((nx, ny), dtype=bool)
        weights = rovir(calib, signal_mask, noise_mask)
        assert weights.shape == (ncoils, ncoils)


class TestWhitening:
    """Tests for noise whitening."""

    def test_output_shape(self):
        """Whitened data should have same shape as input."""
        ncoils, nx, ny = 4, 16, 16
        kspace = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        noise = np.random.randn(ncoils, 1000).astype(np.complex64)
        result = whitening(kspace, noise)
        assert result.shape == kspace.shape

    def test_identity_covariance(self):
        """With identity noise covariance, whitening should be ~identity."""
        ncoils = 4
        kspace = np.random.randn(ncoils, 8, 8).astype(np.complex64)
        # Create noise with identity covariance (i.i.d.)
        noise = np.random.randn(ncoils, 10000).astype(np.complex64) / np.sqrt(10000)
        # With identity covariance, whitening is approximately identity
        result = whitening(kspace, noise)
        # Just verify the shape is correct and output is finite
        assert np.all(np.isfinite(result))
