"""LSMR solver (Fong & Saunders, 2011)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class LSMR(Solver):
    r"""LSMR iterative solver for least-squares problems.

    Solves :math:`\min_x \|Ax - y\|_2` using the LSMR algorithm
    (Fong & Saunders, 2011), which is based on Golub–Kahan
    bidiagonalisation like LSQR but generally converges faster for
    inconsistent or ill-conditioned systems.

    Parameters
    ----------
    A : LinOp
        Forward operator.
    niter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance.
    damp : float
        Tikhonov damping parameter.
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

        # Initialise variables for LSMR
        alphabar = alpha
        zetabar = alpha * beta
        rho = torch.ones(1, dtype=y.real.dtype, device=y.device)
        rhobar = torch.ones(1, dtype=y.real.dtype, device=y.device)
        cbar = torch.ones(1, dtype=y.real.dtype, device=y.device)
        sbar = torch.zeros(1, dtype=y.real.dtype, device=y.device)

        h = v.clone()
        hbar = torch.zeros_like(v)
        x = torch.zeros_like(v) if x0 is None else x0.clone()

        for _ in range(self._niter):
            # Bidiagonalisation step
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

            # Construct rotation Q_{k-1,2k+1}
            if self._damp > 0:
                alphahat = torch.sqrt(alphabar**2 + self._damp**2)
                chat = alphabar / alphahat
                shat = self._damp / alphahat
            else:
                alphahat = alphabar
                chat = torch.ones(1, dtype=y.real.dtype, device=y.device)
                shat = torch.zeros(1, dtype=y.real.dtype, device=y.device)

            rhoold = rho
            rho = torch.sqrt(alphahat**2 + beta**2)
            c = alphahat / rho
            s = beta / rho
            thetanew = s * alpha
            alphabar = c * alpha

            # Construct rotation \bar{Q}_k
            rhobarold = rhobar
            zetaold = zetabar
            thetabar = sbar * rho
            rhotemp = cbar * rho
            rhobar = torch.sqrt(rhotemp**2 + thetanew**2)
            cbar = rhotemp / rhobar
            sbar = thetanew / rhobar
            zeta = cbar * zetabar
            zetabar = -sbar * zetabar

            # Update h, hbar, x
            hbar = h - (thetabar * rho / (rhoold * rhobarold)) * hbar
            x = x + (zeta / (rho * rhobar)) * hbar
            h = v - (thetanew / rho) * h

            # Convergence test
            if zetabar.abs() < self._tol:
                break

        return x
