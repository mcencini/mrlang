"""Power iteration for spectral norm / Lipschitz constant estimation."""

from __future__ import annotations

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class PowerIteration(Solver):
    """Estimate the largest eigenvalue of ``A^H A`` via power iteration.

    This is commonly used to set the step-size in gradient-based solvers
    (step = 1 / eigenvalue).

    Parameters
    ----------
    A : LinOp
        Forward operator.
    niter : int
        Number of power-iteration steps.
    """

    def __init__(self, A: LinOp, niter: int = 30) -> None:
        self._A = A
        self._niter = niter

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the estimated largest eigenvalue as a scalar tensor."""
        if x0 is not None:
            x = x0.clone()
        else:
            x = torch.randn_like(y)

        x = x / torch.sqrt(torch.real(torch.dot(x.flatten(), x.conj().flatten())))

        eigenvalue = torch.zeros(1, dtype=y.real.dtype, device=y.device)
        for _ in range(self._niter):
            y_new = self._A.normal(x)
            eigenvalue = torch.sqrt(
                torch.real(torch.dot(y_new.flatten(), y_new.conj().flatten()))
            )
            if eigenvalue > 0:
                x = y_new / eigenvalue

        return eigenvalue
