"""ADMM (Alternating Direction Method of Multipliers)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp
from mrlang.prox.base import ProxOp


def _symmetric_cg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    x0: torch.Tensor,
    niter: int,
    tol: float = 1e-6,
) -> torch.Tensor:
    """CG for a symmetric positive-definite system ``M x = b``.

    Unlike :class:`~mrlang.iter.cg.CG` (which solves normal equations),
    this directly solves ``M x = b`` where *matvec* computes ``M @ x``.
    """
    x = x0.clone()
    r = rhs - matvec(x)
    p = r.clone()
    rs_old = torch.real(torch.dot(r.flatten(), r.conj().flatten()))

    for _ in range(niter):
        Mp = matvec(p)
        pMp = torch.real(torch.dot(p.flatten(), Mp.conj().flatten()))
        if pMp.abs() < 1e-30:
            break
        alpha = rs_old / pMp
        x = x + alpha * p
        r = r - alpha * Mp
        rs_new = torch.real(torch.dot(r.flatten(), r.conj().flatten()))
        if rs_new.sqrt() / (rs_old.sqrt() + 1e-30) < tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return x


class ADMM(Solver):
    r"""ADMM solver for regularised least-squares problems.

    Solves :math:`\min_x \frac{1}{2}\|Ax - y\|^2 + g(x)` via the
    alternating direction method of multipliers.

    The augmented-Lagrangian splitting introduces a variable *z* and dual
    variable *u*, iterating:

    .. math::
        x^{k+1} &= (A^H A + \rho I)^{-1} (A^H y + \rho (z^k - u^k)) \\
        z^{k+1} &= \mathrm{prox}_{g / \rho}(x^{k+1} + u^k) \\
        u^{k+1} &= u^k + x^{k+1} - z^{k+1}

    Parameters
    ----------
    A : LinOp
        Forward operator.
    prox : ProxOp
        Proximal operator for the regulariser *g*.
    niter : int
        Number of outer ADMM iterations.
    rho : float
        Augmented-Lagrangian penalty parameter.
    cg_niter : int
        Number of CG iterations for the *x*-update sub-problem.
    """

    def __init__(
        self,
        A: LinOp,
        prox: ProxOp,
        niter: int = 30,
        rho: float = 1.0,
        cg_niter: int = 10,
    ) -> None:
        self._A = A
        self._prox = prox
        self._niter = niter
        self._rho = rho
        self._cg_niter = cg_niter

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        A = self._A
        rhs_base = A.adjoint(y)

        if x0 is not None:
            x = x0.clone()
        else:
            x = torch.zeros_like(rhs_base)

        z = x.clone()
        u = torch.zeros_like(x)

        def _aug_matvec(v: torch.Tensor) -> torch.Tensor:
            """Apply (A^H A + rho I) to v."""
            return A.normal(v) + self._rho * v

        for _ in range(self._niter):
            # x-update: solve (A^H A + rho I) x = A^H y + rho (z - u)
            rhs = rhs_base + self._rho * (z - u)
            x = _symmetric_cg(_aug_matvec, rhs, x, self._cg_niter)

            # z-update: proximal step
            z = self._prox(1.0 / self._rho, x + u)

            # u-update: dual variable
            u = u + x - z

        return x
