"""FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp
from mrlang.prox.base import ProxOp


class FISTA(Solver):
    r"""FISTA solver for regularised least-squares problems.

    Solves :math:`\min_x \frac{1}{2}\|Ax - y\|^2 + g(x)` where *g* is
    handled via its proximal operator.

    Parameters
    ----------
    A : LinOp
        Forward operator.
    prox : ProxOp
        Proximal operator for the regulariser *g*.
    niter : int
        Maximum number of iterations.
    step : float, optional
        Step size.  If *None*, estimated via power iteration on ``A^H A``.
    """

    def __init__(
        self,
        A: LinOp,
        prox: ProxOp,
        niter: int = 100,
        step: float | None = None,
    ) -> None:
        self._A = A
        self._prox = prox
        self._niter = niter
        self._step = step

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        A = self._A
        rhs = A.adjoint(y)

        if x0 is not None:
            x = x0.clone()
        else:
            x = torch.zeros_like(rhs)

        # Estimate step size if not provided
        if self._step is not None:
            step = self._step
        else:
            from mrlang.iter.power import PowerIteration

            L = PowerIteration(A).run(rhs)
            step = 1.0 / L.item()

        z = x.clone()
        t = 1.0

        for _ in range(self._niter):
            grad = A.normal(z) - rhs
            x_new = self._prox(step, z - step * grad)
            t_new = (1.0 + (1.0 + 4.0 * t**2) ** 0.5) / 2.0
            z = x_new + ((t - 1.0) / t_new) * (x_new - x)
            x = x_new
            t = t_new

        return x
