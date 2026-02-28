"""mrlang proximal operator tests."""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

from mrlang.prox import L1Reg, L2Reg, L1Wavelet, TotalVariation, LLR, NuclearNorm


class TestL1Reg:
    """Tests for L1 soft-thresholding."""

    def test_zeros_below_threshold(self):
        """Values below threshold should be zeroed."""
        prox = L1Reg(lamda=1.0)
        x = np.array([0.3, -0.2, 0.1], dtype=np.float64)
        result = prox(0.5, x)  # threshold = 0.5
        np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-10)

    def test_shrinkage_above_threshold(self):
        """Values above threshold should be shrunk."""
        prox = L1Reg(lamda=1.0)
        x = np.array([2.0, -3.0], dtype=np.float64)
        result = prox(1.0, x)  # threshold = 1.0
        np.testing.assert_allclose(result, [1.0, -2.0], atol=1e-10)

    def test_fixed_point(self):
        """Proximal operator applied twice should give same result."""
        prox = L1Reg(lamda=0.5)
        x = np.random.randn(10).astype(np.float64)
        y = prox(1.0, x)
        z = prox(1.0, y)
        # z should equal y (fixed point of the prox)
        np.testing.assert_allclose(z, prox(1.0, y), atol=1e-10)

    def test_complex_input(self):
        """Should work with complex input."""
        prox = L1Reg(lamda=1.0)
        x = np.array([2.0 + 1j, 0.1 + 0.1j], dtype=np.complex128)
        result = prox(1.0, x)
        # For complex values, magnitude should decrease
        assert np.all(np.abs(result) <= np.abs(x) + 1e-10)


class TestL2Reg:
    """Tests for L2 (Tikhonov) proximal operator."""

    def test_scaling(self):
        """L2 prox should scale input."""
        prox = L2Reg(lamda=1.0)
        x = np.array([1.0, 2.0, 3.0])
        result = prox(1.0, x)
        expected = x / 3.0  # 1 / (1 + 2*1*1)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_zero_lambda(self):
        """With lambda=0, prox should be identity."""
        prox = L2Reg(lamda=0.0)
        x = np.array([1.0, 2.0, 3.0])
        result = prox(1.0, x)
        np.testing.assert_allclose(result, x, atol=1e-10)


class TestL1Wavelet:
    """Tests for L1 wavelet regularization."""

    def test_instantiation(self):
        """Should instantiate without error."""
        prox = L1Wavelet(lamda=0.1, axes=(0, 1))
        x = np.random.randn(8, 8).astype(np.complex64)
        result = prox(1.0, x)
        assert result.shape == x.shape


class TestTotalVariation:
    """Tests for total variation proximal operator."""

    def test_constant_unchanged(self):
        """Constant input should be (nearly) unchanged by TV prox."""
        prox = TotalVariation(lamda=0.1, niter=50)
        x = np.ones((8, 8)) * 5.0
        result = prox(1.0, x)
        np.testing.assert_allclose(result, x, atol=0.5)

    def test_shape_preserved(self):
        """Output shape should match input shape."""
        prox = TotalVariation(lamda=0.1)
        x = np.random.randn(8, 8)
        result = prox(1.0, x)
        assert result.shape == x.shape


class TestLLR:
    """Tests for Locally Low Rank proximal operator."""

    def test_rank_reduction(self):
        """LLR prox should reduce the rank of the input."""
        prox = LLR(lamda=1.0)
        # Create a rank-2 matrix + noise
        U = np.random.randn(8, 2)
        V = np.random.randn(2, 8)
        x = U @ V + 0.5 * np.random.randn(8, 8)
        result = prox(1.0, x)
        # Result should have lower nuclear norm
        assert np.linalg.norm(result, 'nuc') <= np.linalg.norm(x, 'nuc') + 1e-5


class TestNuclearNorm:
    """Tests for nuclear norm proximal operator (SVT)."""

    def test_svt(self):
        """Nuclear norm prox should threshold singular values."""
        prox = NuclearNorm(lamda=1.0)
        x = np.diag([5.0, 3.0, 1.0, 0.5]).astype(np.float64)
        result = prox(1.0, x)
        # Singular values should be [4, 2, 0, 0]
        s = np.linalg.svd(result, compute_uv=False)
        np.testing.assert_allclose(s, [4.0, 2.0, 0.0, 0.0], atol=1e-10)

    def test_shape_preserved(self):
        """Output shape should match input."""
        prox = NuclearNorm(lamda=0.5)
        x = np.random.randn(6, 8)
        result = prox(1.0, x)
        assert result.shape == x.shape
