"""Conjugate Gradient solver for normal equations (A^H A x = A^H y)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class CG(Solver):
    r"""Conjugate Gradient solver for the (regularised) normal equations.

    Solves:

    .. math::
        \bigl(A^H A + \sum_i \lambda_i^2\, R_i^H R_i\bigr)\, x
        = A^H y

    Parameters
    ----------
    A : LinOp
        Forward operator.
    niter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on relative residual.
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
        self._damp, self._regs = _normalise_regs(damp, regs)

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

        def _matvec(v: torch.Tensor) -> torch.Tensor:
            out = self._A.normal(v)
            for d, R in zip(self._damp, self._regs, strict=True):
                out = out + d**2 * R.normal(v)
            return out

        r = rhs - _matvec(x)
        p = r.clone()
        rs_old = torch.real(torch.dot(r.flatten(), r.conj().flatten()))

        for _ in range(self._niter):
            Ap = _matvec(p)
            pAp = torch.real(
                torch.dot(p.flatten(), Ap.conj().flatten())
            )
            if pAp.abs() < 1e-30:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = torch.real(
                torch.dot(r.flatten(), r.conj().flatten())
            )
            if rs_new.sqrt() / (rs_old.sqrt() + 1e-30) < self._tol:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        return x


def _normalise_regs(
    damp: float | list[float],
    regs: LinOp | list[LinOp] | None,
) -> tuple[list[float], list[LinOp]]:
    """Validate and normalise regulariser arguments.

    Returns ``(damp_list, regs_list)`` of equal length.  If all dampings
    are zero the returned lists are empty (regularisers ignored).
    """
    from mrlang.linop.basic import Identity

    if isinstance(damp, (int, float)):
        damp_list = [float(damp)]
    else:
        damp_list = [float(d) for d in damp]

    # damp == 0 → ignore regularisers
    if all(d == 0.0 for d in damp_list):
        return [], []

    if regs is None:
        regs_list = [Identity() for _ in damp_list]
    elif isinstance(regs, LinOp):
        regs_list = [regs]
    else:
        regs_list = list(regs)

    # Broadcast a single damp to match the number of regs
    if len(damp_list) == 1 and len(regs_list) > 1:
        damp_list = damp_list * len(regs_list)

    if len(damp_list) != len(regs_list):
        raise ValueError(
            f"Length of damp ({len(damp_list)}) must match "
            f"number of regs ({len(regs_list)})."
        )

    return damp_list, regs_list
