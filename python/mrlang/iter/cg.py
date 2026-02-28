"""Conjugate Gradient solver for normal equations (A^H A x = A^H y)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class CG(Solver):
    """Conjugate Gradient solver for the normal equations.

    Solves ``A^H A x = A^H y`` using the standard CG algorithm applied to
    the normal operator ``A^H A``.

    Parameters
    ----------
    A : LinOp
        Forward operator.
    niter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on relative residual.
    """

    def __init__(self, A: LinOp, niter: int = 50, tol: float = 1e-6) -> None:
        self._A = A
        self._niter = niter
        self._tol = tol

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rhs = self._A.adjoint(y)

        if x0 is not None:
            x = x0.clone()
        else:
            x = torch.zeros_like(rhs)

        r = rhs - self._A.normal(x)
        p = r.clone()
        rs_old = torch.real(torch.dot(r.flatten(), r.conj().flatten()))

        for _ in range(self._niter):
            Ap = self._A.normal(p)
            pAp = torch.real(torch.dot(p.flatten(), Ap.conj().flatten()))
            if pAp.abs() < 1e-30:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.real(torch.dot(r.flatten(), r.conj().flatten()))
            if rs_new.sqrt() / (rs_old.sqrt() + 1e-30) < self._tol:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        return x
