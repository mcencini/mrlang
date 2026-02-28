"""Solver base class."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Solver(ABC):
    """Abstract base class for iterative solvers.

    Subclasses must implement :meth:`run`.
    """

    @abstractmethod
    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the solver.

        Parameters
        ----------
        y : torch.Tensor
            Observed data (right-hand side).
        x0 : torch.Tensor, optional
            Initial estimate.  If *None*, starts from zeros.

        Returns
        -------
        torch.Tensor
            Solution estimate.
        """
