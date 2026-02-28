"""ProxOp base class."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class ProxOp(ABC):
    r"""Abstract base class for proximal operators.

    A proximal operator computes:

    .. math::
        \mathrm{prox}_{\alpha g}(x) =
        \arg\min_z \frac{1}{2}\|z - x\|^2 + \alpha\, g(z)

    Subclasses must implement :meth:`__call__`.
    """

    @abstractmethod
    def __call__(self, alpha: float, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the proximal operator.

        Parameters
        ----------
        alpha : float
            Step-size / regularisation weight.
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
        """
