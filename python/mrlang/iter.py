"""Iterative solvers for mrlang."""

import numpy as np

from .core import Solver


class CG(Solver):
    """
    Conjugate Gradient solver for A^H A x = A^H y.

    Parameters
    ----------
    A : LinOp
        Forward linear operator.
    niter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on the residual norm.
    """

    def __init__(self, A, niter=100, tol=1e-6):
        self._A = A
        self.niter = niter
        self.tol = tol

    def _run(self, y, x0=None):
        A = self._A
        b = A.adjoint(y)
        x = np.zeros_like(b) if x0 is None else x0.copy()
        r = b - A.normal(x)
        p = r.copy()
        rs_old = np.real(np.vdot(r, r))

        for _ in range(self.niter):
            Ap = A.normal(p)
            pAp = np.real(np.vdot(p, Ap))
            if pAp == 0:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = np.real(np.vdot(r, r))
            if np.sqrt(rs_new) < self.tol:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        return x


class FISTA(Solver):
    """
    Fast Iterative Shrinkage-Thresholding Algorithm (FISTA).

    Solves:  min_x  (1/2)||Ax - y||^2 + g(x)

    where g has a proximal operator.

    Parameters
    ----------
    A : LinOp
        Forward linear operator.
    prox : Prox
        Proximal operator for the regularizer.
    niter : int
        Maximum number of iterations.
    step : float or None
        Step size. If None, uses 1/L where L is estimated.
    """

    def __init__(self, A, prox, niter=100, step=None):
        self._A = A
        self._prox = prox
        self.niter = niter
        self.step = step

    def _run(self, y, x0=None):
        A = self._A
        prox = self._prox

        x = np.zeros(A.ishape, dtype=y.dtype) if x0 is None else x0.copy()
        z = x.copy()
        t = 1.0

        step = self.step
        if step is None:
            # Estimate step size via power iteration
            step = 1.0 / self._estimate_lipschitz(A, x)

        for _ in range(self.niter):
            x_old = x.copy()
            grad = A.adjoint(A.forward(z) - y)
            x = prox(step, z - step * grad)
            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t**2)) / 2.0
            z = x + ((t - 1.0) / t_new) * (x - x_old)
            t = t_new

        return x

    @staticmethod
    def _estimate_lipschitz(A, x, niter=20):
        """Power iteration to estimate the spectral norm of A^H A."""
        b = np.random.randn(*x.shape).astype(x.dtype)
        for _ in range(niter):
            b = A.normal(b)
            norm = np.sqrt(np.real(np.vdot(b, b)))
            if norm == 0:
                return 1.0
            b /= norm
        return norm


class PGD(Solver):
    """
    Proximal Gradient Descent (ISTA).

    Solves:  min_x  (1/2)||Ax - y||^2 + g(x)

    Parameters
    ----------
    A : LinOp
        Forward linear operator.
    prox : Prox
        Proximal operator for the regularizer.
    niter : int
        Maximum number of iterations.
    step : float
        Step size.
    """

    def __init__(self, A, prox, niter=100, step=1.0):
        self._A = A
        self._prox = prox
        self.niter = niter
        self.step = step

    def _run(self, y, x0=None):
        A = self._A
        x = np.zeros(A.ishape, dtype=y.dtype) if x0 is None else x0.copy()

        for _ in range(self.niter):
            grad = A.adjoint(A.forward(x) - y)
            x = self._prox(self.step, x - self.step * grad)

        return x


class ADMM(Solver):
    """
    Alternating Direction Method of Multipliers (ADMM).

    Solves:  min_x  (1/2)||Ax - y||^2 + g(x)

    via the splitting: x = z, and solving with augmented Lagrangian.

    Parameters
    ----------
    A : LinOp
        Forward linear operator.
    prox : Prox
        Proximal operator for the regularizer.
    niter : int
        Maximum number of outer iterations.
    rho : float
        ADMM penalty parameter.
    cg_niter : int
        Number of CG iterations for the x-update.
    """

    def __init__(self, A, prox, niter=50, rho=1.0, cg_niter=10):
        self._A = A
        self._prox = prox
        self.niter = niter
        self.rho = rho
        self.cg_niter = cg_niter

    def _run(self, y, x0=None):
        A = self._A
        prox = self._prox
        rho = self.rho

        x = np.zeros(A.ishape, dtype=y.dtype) if x0 is None else x0.copy()
        z = x.copy()
        u = np.zeros_like(x)

        for _ in range(self.niter):
            # x-update: solve (A^H A + rho I) x = A^H y + rho (z - u)
            rhs = A.adjoint(y) + rho * (z - u)
            x = self._cg_solve(A, rhs, rho, x)

            # z-update: prox of g
            z = prox(1.0 / rho, x + u)

            # u-update (dual variable)
            u = u + x - z

        return x

    def _cg_solve(self, A, rhs, rho, x0):
        """Solve (A^H A + rho I) x = rhs using CG."""
        x = x0.copy()
        r = rhs - (A.normal(x) + rho * x)
        p = r.copy()
        rs_old = np.real(np.vdot(r, r))

        for _ in range(self.cg_niter):
            Ap = A.normal(p) + rho * p
            pAp = np.real(np.vdot(p, Ap))
            if pAp == 0:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = np.real(np.vdot(r, r))
            if np.sqrt(rs_new) < 1e-10:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        return x


class IRGNM(Solver):
    """
    Iteratively Regularized Gauss-Newton Method for nonlinear problems.

    Solves the nonlinear problem by iteratively linearizing and solving
    regularized subproblems using an inner solver.

    Parameters
    ----------
    F : callable
        Forward model ``F(x) -> y``. Must also support ``F.jacobian(x)``
        returning a ``LinOp``.
    inner_solver_factory : callable
        Factory ``(A, reg) -> Solver`` to build the inner solver at each
        Gauss-Newton step.
    prox : Prox
        Proximal operator for regularization.
    niter : int
        Number of outer Gauss-Newton iterations.
    alpha0 : float
        Initial regularization parameter.
    q : float
        Decay factor for regularization: alpha_k = alpha0 * q^k.
    """

    def __init__(self, F, inner_solver_factory, prox, niter=10, alpha0=1.0, q=2.0 / 3.0):
        self._F = F
        self._inner_factory = inner_solver_factory
        self._prox = prox
        self.niter = niter
        self.alpha0 = alpha0
        self.q = q

    def _run(self, y, x0=None):
        F = self._F
        x = np.zeros_like(y) if x0 is None else x0.copy()

        alpha = self.alpha0
        for _ in range(self.niter):
            # Linearize at current x
            residual = y - F(x)
            J = F.jacobian(x)

            # Build inner solver with current regularization
            inner = self._inner_factory(J, self._prox)
            dx = inner.run(residual)

            x = x + dx
            alpha *= self.q

        return x
