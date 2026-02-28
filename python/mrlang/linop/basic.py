"""Basic linear operators: Identity, Diagonal, Scaling, Masking."""

from __future__ import annotations

import torch

from mrlang.linop.base import LinOp


class Identity(LinOp):
    """Identity operator: ``I(x) == x``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Diagonal(LinOp):
    """Element-wise multiplication by a diagonal vector *d*.

    Parameters
    ----------
    d : torch.Tensor
        Diagonal entries.
    """

    def __init__(self, d: torch.Tensor) -> None:
        self._d = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._d * x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._d.conj() * x

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return (self._d.conj() * self._d) * x


class Scaling(LinOp):
    """Uniform scaling: ``S(x) == alpha * x``.

    Parameters
    ----------
    alpha : float or complex
        Scaling factor.
    """

    def __init__(self, alpha: float | complex) -> None:
        self._alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._alpha * x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        alpha_conj = (
            self._alpha.conjugate()
            if isinstance(self._alpha, complex)
            else self._alpha
        )
        return alpha_conj * x

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        alpha_sq = abs(self._alpha) ** 2
        return alpha_sq * x


class Masking(LinOp):
    """Binary masking / subsampling operator.

    Keeps entries where *mask* is ``True`` (or non-zero) and zeros
    out the rest.

    Parameters
    ----------
    mask : torch.Tensor
        Boolean or binary mask.
    """

    def __init__(self, mask: torch.Tensor) -> None:
        self._mask = mask.bool()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._mask

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._mask

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._mask
