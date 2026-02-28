"""Basic proximal operators: L1 (soft-threshold), L2 (Tikhonov)."""

from __future__ import annotations

import torch

from mrlang.prox.base import ProxOp


class L1(ProxOp):
    r"""L1-norm proximal operator (soft-thresholding).

    .. math::
        \mathrm{prox}_{\alpha \lambda \|\cdot\|_1}(x)
        = \mathrm{sign}(x) \max(|x| - \alpha\lambda, 0)

    Parameters
    ----------
    lamda : float
        Regularisation weight (note: *lamda* to avoid shadowing the
        Python built-in ``lambda``).
    """

    def __init__(self, lamda: float = 1.0) -> None:
        self._lamda = lamda

    def __call__(self, alpha: float, x: torch.Tensor) -> torch.Tensor:
        threshold = alpha * self._lamda
        # Works for both real and complex tensors
        if x.is_complex():
            magnitude = x.abs()
            return x * torch.clamp(magnitude - threshold, min=0) / (magnitude + 1e-12)
        return torch.sign(x) * torch.clamp(x.abs() - threshold, min=0)


class L2(ProxOp):
    r"""L2-norm (Tikhonov) proximal operator.

    .. math::
        \mathrm{prox}_{\alpha \lambda \|\cdot\|_2^2}(x)
        = \frac{x}{1 + 2\alpha\lambda}

    Parameters
    ----------
    lamda : float
        Regularisation weight.
    """

    def __init__(self, lamda: float = 1.0) -> None:
        self._lamda = lamda

    def __call__(self, alpha: float, x: torch.Tensor) -> torch.Tensor:
        return x / (1.0 + 2.0 * alpha * self._lamda)
