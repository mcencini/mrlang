"""LSMR solver (Fong & Saunders, 2011)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class LSMR(Solver):
    r"""LSMR iterative solver for (regularised) least-squares problems.

    Solves:

    .. math::
        \min_x \|Ax - y\|^2 + \sum_i \lambda_i^2 \|R_i x\|^2

    using the LSMR algorithm (Fong & Saunders, 2011), which is based on
    Golub–Kahan bidiagonalisation like LSQR but generally converges
    faster for inconsistent or ill-conditioned systems.

    Parameters
    ----------
    A : LinOp
        Forward operator.
    niter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance.
    damp : float or list[float]
        Damping weight(s).  A single float applies the same weight to
        every regulariser.  If ``damp=0`` (default) regularisers are
        ignored.
    regs : LinOp or list[LinOp], optional
        Regularisation operator(s).  When *None* and ``damp > 0``, the
        identity is assumed (Tikhonov regularisation).
    """

    def __init__(
        self,
        A: LinOp,
        niter: int = 50,
        tol: float = 1e-6,
        damp: float | list[float] = 0.0,
        regs: LinOp | list[LinOp] | None = None,
    ) -> None:
        self._A = A
        self._niter = niter
        self._tol = tol

        from mrlang.iter.cg import _normalise_regs

        self._damp, self._regs = _normalise_regs(damp, regs)

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        A = self._A
        damp = self._damp
        regs = self._regs

        def _forward(v: torch.Tensor) -> torch.Tensor:
            parts = [A.forward(v)]
            for d, R in zip(damp, regs, strict=True):
                parts.append(d * R.forward(v))
            return torch.cat([p.flatten() for p in parts])

        def _adjoint(u_flat: torch.Tensor) -> torch.Tensor:
            sizes = [y.numel()]
            for d, R in zip(damp, regs, strict=True):
                sizes.append(R.forward(torch.zeros_like(y)).numel())
            chunks = torch.split(u_flat, sizes)
            out = A.adjoint(chunks[0].reshape(y.shape))
            for i, (d, R) in enumerate(
                zip(damp, regs, strict=True)
            ):
                out = out + d * R.adjoint(chunks[i + 1].reshape(y.shape))
            return out

        # Build augmented RHS
        if regs:
            rhs_parts = [y.flatten()]
            for d, R in zip(damp, regs, strict=True):
                rhs_parts.append(
                    torch.zeros(
                        R.forward(torch.zeros_like(y)).numel(),
                        dtype=y.dtype,
                        device=y.device,
                    )
                )
            y_aug = torch.cat(rhs_parts)
        else:
            y_aug = y.flatten()

        # Initialisation (Golub–Kahan bidiagonalisation)
        u = y_aug.clone()
        beta = torch.sqrt(
            torch.real(torch.dot(u.flatten(), u.conj().flatten()))
        )
        if beta > 0:
            u = u / beta

        v = _adjoint(u) if regs else A.adjoint(u.reshape(y.shape))
        v = v.flatten()
        alpha = torch.sqrt(
            torch.real(torch.dot(v.flatten(), v.conj().flatten()))
        )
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
        x = (
            torch.zeros_like(v)
            if x0 is None
            else x0.clone().flatten()
        )

        for _ in range(self._niter):
            # Bidiagonalisation step
            Av = _forward(v) if regs else A.forward(v.reshape(y.shape)).flatten()
            u = Av - alpha * u
            beta = torch.sqrt(
                torch.real(torch.dot(u.flatten(), u.conj().flatten()))
            )
            if beta > 0:
                u = u / beta

            ATu = _adjoint(u) if regs else A.adjoint(u.reshape(y.shape)).flatten()
            v = ATu - beta * v
            alpha = torch.sqrt(
                torch.real(torch.dot(v.flatten(), v.conj().flatten()))
            )
            if alpha > 0:
                v = v / alpha

            # Construct rotation
            alphahat = alphabar

            rhoold = rho
            rho = torch.sqrt(alphahat**2 + beta**2)
            c = alphahat / rho
            s = beta / rho
            thetanew = s * alpha
            alphabar = c * alpha

            # Construct rotation \bar{Q}_k
            rhobarold = rhobar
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

        return x.reshape(y.shape)
