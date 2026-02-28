"""LSQR solver (Paige & Saunders, 1982)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class LSQR(Solver):
    r"""LSQR iterative solver for least-squares problems.

    Solves :math:`\min_x \|Ax - y\|_2` using the Golub–Kahan
    bidiagonalisation procedure (Paige & Saunders, 1982).

    Parameters
    ----------
    A : LinOp
        Forward operator.
    niter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance.
    damp : float
        Tikhonov damping parameter (``damp > 0`` solves the damped
        least-squares problem :math:`\min_x \|Ax - y\|^2 + damp^2\|x\|^2`).
    """

    def __init__(
        self,
        A: LinOp,
        niter: int = 50,
        tol: float = 1e-6,
        damp: float = 0.0,
    ) -> None:
        self._A = A
        self._niter = niter
        self._tol = tol
        self._damp = damp

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        A = self._A

        # Initialisation (Golub–Kahan bidiagonalisation)
        u = y.clone()
        beta = torch.sqrt(torch.real(torch.dot(u.flatten(), u.conj().flatten())))
        if beta > 0:
            u = u / beta

        v = A.adjoint(u)
        alpha = torch.sqrt(torch.real(torch.dot(v.flatten(), v.conj().flatten())))
        if alpha > 0:
            v = v / alpha

        w = v.clone()
        x = torch.zeros_like(v) if x0 is None else x0.clone()

        phibar = beta
        rhobar = alpha

        for _ in range(self._niter):
            # Bidiagonalisation
            u = A.forward(v) - alpha * u
            beta = torch.sqrt(torch.real(torch.dot(u.flatten(), u.conj().flatten())))
            if beta > 0:
                u = u / beta

            v = A.adjoint(u) - beta * v
            alpha = torch.sqrt(
                torch.real(torch.dot(v.flatten(), v.conj().flatten()))
            )
            if alpha > 0:
                v = v / alpha

            # Construct and apply rotation for damping
            if self._damp > 0:
                rhobar1 = torch.sqrt(rhobar**2 + self._damp**2)
                cs1 = rhobar / rhobar1
                rhobar = rhobar1
                phibar = cs1 * phibar

            # Construct and apply next rotation
            rho = torch.sqrt(rhobar**2 + beta**2)
            cs = rhobar / rho
            sn = beta / rho
            theta = sn * alpha
            rhobar = -cs * alpha
            phi = cs * phibar
            phibar = sn * phibar

            # Update solution
            x = x + (phi / rho) * w
            w = v - (theta / rho) * w

            # Check convergence
            if phibar.abs() < self._tol:
                break

        return x
