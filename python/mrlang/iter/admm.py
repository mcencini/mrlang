"""ADMM (Alternating Direction Method of Multipliers)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.iter.cg import CG
from mrlang.linop.base import LinOp
from mrlang.prox.base import ProxOp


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

        # Build the augmented normal operator: A^H A + rho * I
        from mrlang.linop.basic import Identity, Scaling

        rho_I = Scaling(self._rho)
        aug_op = _AugmentedNormalOp(A, self._rho)

        for _ in range(self._niter):
            # x-update: solve (A^H A + rho I) x = A^H y + rho (z - u)
            rhs = rhs_base + self._rho * (z - u)
            cg = CG(aug_op, niter=self._cg_niter)
            x = cg.run(rhs, x0=x)

            # z-update: proximal step
            z = self._prox(1.0 / self._rho, x + u)

            # u-update: dual variable
            u = u + x - z

        return x


class _AugmentedNormalOp(LinOp):
    """Helper: wraps ``A^H A + rho * I`` as a symmetric LinOp for CG."""

    def __init__(self, A: LinOp, rho: float) -> None:
        self._A = A
        self._rho = rho

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._A.normal(x) + self._rho * x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        # The normal operator is self-adjoint
        return self.forward(x)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        # Self-adjoint → normal = forward
        return self.forward(x)
