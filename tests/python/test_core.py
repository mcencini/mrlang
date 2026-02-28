"""mrlang core base classes and decorator tests."""

import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

from mrlang.core import (
    LinOp,
    Compose,
    Add,
    Scale,
    Diag,
    Prox,
    Solver,
    SensitivityOp,
    OffResonanceOp,
    with_sens,
    with_offres,
)
from mrlang.linop import FFT


class SimpleLinOp(LinOp):
    """Simple 2x scaling operator for testing."""

    def __init__(self, shape):
        super().__init__(shape, shape)

    def _forward(self, x):
        return 2.0 * x

    def _adjoint(self, x):
        return 2.0 * x


class TestLinOpAlgebra:
    """Tests for operator algebra (compose, add, scale)."""

    def test_compose(self):
        """Compose of two operators: (A * B) x = A(B(x))."""
        shape = (4,)
        A = SimpleLinOp(shape)
        B = SimpleLinOp(shape)
        C = A * B
        x = np.ones(shape, dtype=np.complex64)
        y = C.forward(x)
        np.testing.assert_allclose(y, 4.0 * x, atol=1e-6)

    def test_compose_adjoint(self):
        """Adjoint of compose: (A * B)^H = B^H * A^H."""
        shape = (4,)
        A = SimpleLinOp(shape)
        B = SimpleLinOp(shape)
        C = A * B
        x = np.ones(shape, dtype=np.complex64)
        y = C.adjoint(x)
        np.testing.assert_allclose(y, 4.0 * x, atol=1e-6)

    def test_add(self):
        """Sum of operators: (A + B) x = A(x) + B(x)."""
        shape = (4,)
        A = SimpleLinOp(shape)
        B = SimpleLinOp(shape)
        S = A + B
        x = np.ones(shape, dtype=np.complex64)
        y = S.forward(x)
        np.testing.assert_allclose(y, 4.0 * x, atol=1e-6)

    def test_scale(self):
        """Scaled operator: (s * A) x = s * A(x)."""
        shape = (4,)
        A = SimpleLinOp(shape)
        S = 3.0 * A
        x = np.ones(shape, dtype=np.complex64)
        y = S.forward(x)
        np.testing.assert_allclose(y, 6.0 * x, atol=1e-6)

    def test_scale_adjoint(self):
        """Adjoint of scaled: (s * A)^H = conj(s) * A^H."""
        shape = (4,)
        A = SimpleLinOp(shape)
        S = (1 + 1j) * A
        x = np.ones(shape, dtype=np.complex64)
        y = S.adjoint(x)
        np.testing.assert_allclose(y, (1 - 1j) * 2.0 * x, atol=1e-6)

    def test_normal(self):
        """Normal operator: A^H A x."""
        shape = (4,)
        A = SimpleLinOp(shape)
        x = np.ones(shape, dtype=np.complex64)
        y = A.normal(x)
        np.testing.assert_allclose(y, 4.0 * x, atol=1e-6)


class TestDiag:
    """Tests for diagonal operator."""

    def test_diag_forward(self):
        """Diagonal forward: D x = d * x."""
        d = np.array([1.0, 2.0, 3.0], dtype=np.complex64)
        D = Diag(d)
        x = np.ones(3, dtype=np.complex64)
        y = D.forward(x)
        np.testing.assert_allclose(y, d, atol=1e-6)

    def test_diag_adjoint(self):
        """Diagonal adjoint: D^H x = conj(d) * x."""
        d = np.array([1 + 1j, 2 + 0j, 0 + 3j], dtype=np.complex64)
        D = Diag(d)
        x = np.ones(3, dtype=np.complex64)
        y = D.adjoint(x)
        np.testing.assert_allclose(y, np.conj(d), atol=1e-6)

    def test_diag_adjoint_consistency(self):
        """<Dx, y> = <x, D^H y>."""
        d = np.random.randn(8).astype(np.complex64) + 1j * np.random.randn(8).astype(np.complex64)
        D = Diag(d)
        x = np.random.randn(8).astype(np.complex64)
        y = np.random.randn(8).astype(np.complex64)
        lhs = np.vdot(D.forward(x), y)
        rhs = np.vdot(x, D.adjoint(y))
        np.testing.assert_allclose(lhs, rhs, atol=1e-4)


class TestDecoratorSystem:
    """Tests for the mri-nufft-inspired decorator system."""

    def test_with_sens(self):
        """SensitivityOp should wrap base operator with coil maps."""
        ncoils, nx, ny = 2, 4, 4
        shape = (nx, ny)
        base_op = FFT(shape)
        sens_maps = np.ones((ncoils, nx, ny), dtype=np.complex64) / np.sqrt(ncoils)
        op = with_sens(base_op, sens_maps)
        assert isinstance(op, SensitivityOp)
        assert op.ishape == shape
        assert op.oshape == (ncoils, nx, ny)

    def test_sens_adjoint_consistency(self):
        """Sensitivity decorator adjoint test."""
        ncoils, nx, ny = 2, 4, 4
        shape = (nx, ny)
        base_op = FFT(shape)
        sens_maps = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        op = with_sens(base_op, sens_maps)

        x = np.random.randn(nx, ny).astype(np.complex64)
        y = np.random.randn(ncoils, nx, ny).astype(np.complex64)
        lhs = np.vdot(op.forward(x), y)
        rhs = np.vdot(x, op.adjoint(y))
        np.testing.assert_allclose(lhs, rhs, atol=1e-3)

    def test_with_offres(self):
        """OffResonanceOp should wrap base operator with B0 correction."""
        nx, ny = 4, 4
        shape = (nx, ny)
        base_op = FFT(shape)
        B0map = np.zeros((nx, ny), dtype=np.float32)
        op = with_offres(base_op, B0map, dt=1e-5)
        assert isinstance(op, OffResonanceOp)
        assert op.ishape == shape
        assert op.oshape == shape

    def test_offres_zero_b0(self):
        """With zero B0, off-resonance decorator should be identity."""
        nx, ny = 4, 4
        shape = (nx, ny)
        base_op = FFT(shape)
        B0map = np.zeros((nx, ny), dtype=np.float32)
        op = with_offres(base_op, B0map, dt=1e-5)
        x = np.random.randn(nx, ny).astype(np.complex64)
        y_plain = base_op.forward(x)
        y_offres = op.forward(x)
        np.testing.assert_allclose(y_offres, y_plain, atol=1e-5)

    def test_composable_decorators(self):
        """Multiple decorators should compose correctly."""
        ncoils, nx, ny = 2, 4, 4
        shape = (nx, ny)
        base_op = FFT(shape)
        B0map = np.zeros((nx, ny), dtype=np.float32)
        sens_maps = np.ones((ncoils, nx, ny), dtype=np.complex64) / np.sqrt(ncoils)

        # Build: sensitivity(offres(FFT))
        op = with_offres(base_op, B0map, dt=1e-5)
        op = with_sens(op, sens_maps)

        assert op.ishape == shape
        assert op.oshape == (ncoils, nx, ny)

        x = np.random.randn(nx, ny).astype(np.complex64)
        y = op.forward(x)
        assert y.shape == (ncoils, nx, ny)


class TestBaseClassInterfaces:
    """Tests for base class abstract interface."""

    def test_linop_not_implemented(self):
        """Base LinOp should raise NotImplementedError."""
        op = LinOp((4,), (4,))
        with pytest.raises(NotImplementedError):
            op.forward(np.zeros(4))

    def test_prox_not_implemented(self):
        """Base Prox should raise NotImplementedError."""
        p = Prox()
        with pytest.raises(NotImplementedError):
            p(1.0, np.zeros(4))

    def test_solver_not_implemented(self):
        """Base Solver should raise NotImplementedError."""
        s = Solver()
        with pytest.raises(NotImplementedError):
            s.run(np.zeros(4))
