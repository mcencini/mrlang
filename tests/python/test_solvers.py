"""Tests for iterative solvers (CG, LSQR, LSMR, FISTA, ADMM, PowerIteration)."""

import pytest
import torch

from mrlang.embedding import PythonOperator, PythonSolver
from mrlang.iter import ADMM, CG, FISTA, LSMR, LSQR, PowerIteration
from mrlang.linop import Diagonal, Identity
from mrlang.prox import L1, L2


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_diagonal_problem(n=64, seed=42):
    """Create a well-conditioned diagonal least-squares problem.

    Returns (op, y, x_true) where op is a Diagonal LinOp and
    y = op.forward(x_true).
    """
    torch.manual_seed(seed)
    d = 1.0 + torch.rand(n)  # eigenvalues in [1, 2]
    x_true = torch.randn(n)
    op = Diagonal(d)
    y = op.forward(x_true)
    return op, y, x_true


# ------------------------------------------------------------------
# CG
# ------------------------------------------------------------------

class TestCG:
    def test_identity_solve(self):
        """CG with identity operator should return y."""
        op = Identity()
        y = torch.randn(10)
        x = CG(op, niter=10).run(y)
        assert torch.allclose(x, y, atol=1e-5)

    def test_diagonal_solve(self):
        """CG should recover x_true for a well-conditioned diagonal system."""
        op, y, x_true = _make_diagonal_problem()
        x = CG(op, niter=100, tol=1e-10).run(y)
        assert torch.allclose(x, x_true, atol=1e-4)

    def test_warm_start(self):
        """Starting from a good initial guess should converge faster."""
        op, y, x_true = _make_diagonal_problem()
        x = CG(op, niter=5).run(y, x0=x_true + 0.01 * torch.randn_like(x_true))
        assert torch.allclose(x, x_true, atol=1e-2)


# ------------------------------------------------------------------
# LSQR
# ------------------------------------------------------------------

class TestLSQR:
    def test_identity_solve(self):
        op = Identity()
        y = torch.randn(10)
        x = LSQR(op, niter=20).run(y)
        assert torch.allclose(x, y, atol=1e-4)

    def test_diagonal_solve(self):
        op, y, x_true = _make_diagonal_problem()
        x = LSQR(op, niter=100, tol=1e-10).run(y)
        assert torch.allclose(x, x_true, atol=1e-3)

    def test_damped(self):
        """With damping, solution should be shrunk towards zero."""
        op, y, x_true = _make_diagonal_problem()
        x_damped = LSQR(op, niter=100, damp=1.0).run(y)
        assert x_damped.norm() < x_true.norm()


# ------------------------------------------------------------------
# LSMR
# ------------------------------------------------------------------

class TestLSMR:
    def test_identity_solve(self):
        op = Identity()
        y = torch.randn(10)
        x = LSMR(op, niter=20).run(y)
        assert torch.allclose(x, y, atol=1e-4)

    def test_diagonal_solve(self):
        op, y, x_true = _make_diagonal_problem()
        x = LSMR(op, niter=100, tol=1e-10).run(y)
        assert torch.allclose(x, x_true, atol=1e-3)

    def test_damped(self):
        op, y, x_true = _make_diagonal_problem()
        x_damped = LSMR(op, niter=100, damp=1.0).run(y)
        assert x_damped.norm() < x_true.norm()


# ------------------------------------------------------------------
# FISTA
# ------------------------------------------------------------------

class TestFISTA:
    def test_l2_regularised(self):
        """FISTA + L2 on a diagonal problem should approximate the solution."""
        op, y, x_true = _make_diagonal_problem(n=32)
        prox = L2(lamda=0.001)
        x = FISTA(op, prox, niter=200).run(y)
        # Not exactly x_true because of regularisation, but should be close
        assert (x - x_true).norm() / x_true.norm() < 0.1

    def test_l1_sparsity(self):
        """FISTA + L1 should produce a sparser solution than x_true."""
        torch.manual_seed(0)
        n = 64
        d = 1.0 + torch.rand(n)
        x_true = torch.zeros(n)
        x_true[:5] = torch.randn(5)  # sparse ground truth
        op = Diagonal(d)
        y = op.forward(x_true)
        prox = L1(lamda=0.01)
        x = FISTA(op, prox, niter=200).run(y)
        # Most entries should be near-zero
        assert (x.abs() < 0.1).sum() > n // 2


# ------------------------------------------------------------------
# ADMM
# ------------------------------------------------------------------

class TestADMM:
    def test_l2_regularised(self):
        """ADMM + L2 should approximate the least-squares solution."""
        op, y, x_true = _make_diagonal_problem(n=32)
        prox = L2(lamda=0.001)
        x = ADMM(op, prox, niter=50, rho=1.0, cg_niter=20).run(y)
        assert (x - x_true).norm() / x_true.norm() < 0.1


# ------------------------------------------------------------------
# Power Iteration
# ------------------------------------------------------------------

class TestPowerIteration:
    def test_diagonal_eigenvalue(self):
        """Should estimate the largest eigenvalue of D^H D = D^2."""
        d = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        op = Diagonal(d)
        eig = PowerIteration(op, niter=100).run(torch.randn(5))
        # Largest eigenvalue of D^H D = max(d^2) = 25
        assert abs(eig.item() - 25.0) < 0.1

    def test_identity(self):
        eig = PowerIteration(Identity(), niter=50).run(torch.randn(10))
        assert abs(eig.item() - 1.0) < 0.1


# ------------------------------------------------------------------
# PythonSolver embedding
# ------------------------------------------------------------------

class TestPythonSolver:
    def test_custom_solver(self):
        """PythonSolver wraps a user-defined solve function."""
        def my_solve(y, x0):
            return y * 0.5

        solver = PythonSolver(solve_fn=my_solve)
        y = torch.tensor([4.0, 6.0])
        result = solver.run(y)
        assert torch.allclose(result, torch.tensor([2.0, 3.0]))

    def test_with_initial_guess(self):
        def my_solve(y, x0):
            if x0 is not None:
                return x0 + y
            return y

        solver = PythonSolver(solve_fn=my_solve)
        y = torch.tensor([1.0])
        x0 = torch.tensor([10.0])
        assert torch.allclose(solver.run(y, x0), torch.tensor([11.0]))
        assert torch.allclose(solver.run(y), torch.tensor([1.0]))
