"""mrlang iterative solver tests."""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

from mrlang.core import LinOp, Diag
from mrlang.linop import FFT
from mrlang.prox import L1Reg, L2Reg
from mrlang.iter import CG, FISTA, PGD, ADMM


class SimpleScale(LinOp):
    """Simple diagonal operator for testing: A x = diag(s) * x."""

    def __init__(self, scale):
        shape = scale.shape
        super().__init__(shape, shape)
        self._scale = scale

    def _forward(self, x):
        return self._scale * x

    def _adjoint(self, x):
        return np.conj(self._scale) * x


class TestCG:
    """Tests for Conjugate Gradient solver."""

    def test_identity(self):
        """CG with identity should recover the input."""
        shape = (8,)
        A = SimpleScale(np.ones(shape, dtype=np.complex64))
        solver = CG(A, niter=10)
        y = np.random.randn(*shape).astype(np.complex64)
        x = solver.run(y)
        np.testing.assert_allclose(x, y, atol=1e-4)

    def test_diagonal(self):
        """CG with diagonal operator should recover the solution."""
        shape = (8,)
        s = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.complex64)
        A = SimpleScale(s)
        x_true = np.random.randn(*shape).astype(np.complex64)
        y = A.forward(x_true)
        solver = CG(A, niter=50)
        x_rec = solver.run(y)
        np.testing.assert_allclose(x_rec, x_true, atol=1e-3)

    def test_convergence(self):
        """CG residual should decrease."""
        shape = (16,)
        s = np.random.rand(*shape).astype(np.complex64) + 0.1
        A = SimpleScale(s)
        x_true = np.random.randn(*shape).astype(np.complex64)
        y = A.forward(x_true)

        x_few = CG(A, niter=2).run(y)
        x_many = CG(A, niter=50).run(y)

        err_few = np.linalg.norm(x_few - x_true)
        err_many = np.linalg.norm(x_many - x_true)
        assert err_many < err_few or err_many < 1e-4


class TestFISTA:
    """Tests for FISTA solver."""

    def test_l1_sparse(self):
        """FISTA with L1 should recover sparse signal."""
        shape = (32,)
        A = SimpleScale(np.ones(shape, dtype=np.complex64))
        prox = L1Reg(lamda=0.1)

        # Create sparse ground truth
        x_true = np.zeros(shape, dtype=np.complex64)
        x_true[5] = 3.0
        x_true[15] = -2.0
        x_true[25] = 1.5

        y = A.forward(x_true)
        solver = FISTA(A, prox, niter=100, step=0.5)
        x_rec = solver.run(y)

        # Should be close to ground truth
        np.testing.assert_allclose(x_rec, x_true, atol=0.5)

    def test_l2_recovery(self):
        """FISTA with L2 prox should give reasonable reconstruction."""
        shape = (16,)
        s = np.ones(shape, dtype=np.complex64) * 2.0
        A = SimpleScale(s)
        prox = L2Reg(lamda=0.01)
        x_true = np.random.randn(*shape).astype(np.complex64)
        y = A.forward(x_true)
        solver = FISTA(A, prox, niter=50, step=0.1)
        x_rec = solver.run(y)
        # Should converge reasonably close
        assert np.linalg.norm(x_rec - x_true) / np.linalg.norm(x_true) < 0.5


class TestPGD:
    """Tests for Proximal Gradient Descent."""

    def test_l1_shrinkage(self):
        """PGD with L1 should produce sparse output."""
        shape = (16,)
        A = SimpleScale(np.ones(shape, dtype=np.complex64))
        prox = L1Reg(lamda=0.5)
        x_true = np.zeros(shape, dtype=np.complex64)
        x_true[3] = 5.0
        y = A.forward(x_true)
        solver = PGD(A, prox, niter=50, step=0.5)
        x_rec = solver.run(y)
        # Most entries should be zero or near zero
        assert np.sum(np.abs(x_rec) > 0.1) <= 5


class TestADMM:
    """Tests for ADMM solver."""

    def test_identity_l2(self):
        """ADMM with identity and L2 should recover scaled input."""
        shape = (8,)
        A = SimpleScale(np.ones(shape, dtype=np.complex64))
        prox = L2Reg(lamda=0.01)
        x_true = np.random.randn(*shape).astype(np.complex64)
        y = A.forward(x_true)
        solver = ADMM(A, prox, niter=50, rho=1.0, cg_niter=20)
        x_rec = solver.run(y)
        # Should recover well with small regularization
        np.testing.assert_allclose(x_rec, x_true, atol=0.5)
