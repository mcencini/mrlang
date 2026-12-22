"""Operators written in PyTorch by the user, inside compiled compositions."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from ._linop import _DERIVED, LinearOperator


class TorchOp(LinearOperator):
    """A linear operator given as a PyTorch function, for prototyping.

    It composes with compiled operators like any other: in a product, the
    compiled factors on either side of it are still planned and fused among
    themselves, and it runs as a step of its own between them.  Its plan line
    says so.

    Parameters
    ----------
    forward : callable ``x -> y``
        Must be linear in ``x``.
    ishape, oshape : tuples
    adjoint : callable ``y -> x``, optional
        When missing, the adjoint is derived from ``forward`` by automatic
        differentiation (one backward pass through it per application).
    name : str
        Shown in plans.
    """

    _native = True
    _label = "PyTorch function, not fused"
    toeplitz = False

    def __init__(
        self,
        forward: Callable[[torch.Tensor], torch.Tensor],
        ishape: Sequence[int],
        oshape: Sequence[int],
        adjoint: Callable[[torch.Tensor], torch.Tensor] | None = None,
        name: str = "TorchOp",
    ) -> None:
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)
        self._forward, self._adjoint = forward, adjoint
        self.adjoint = False
        self.name = name

    @property
    def H(self) -> LinearOperator:
        if "_H" not in self.__dict__:
            other = object.__new__(type(self))
            other.__dict__.update(
                {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
            )
            other.adjoint = not self.adjoint
            other.ishape, other.oshape = self.oshape, self.ishape
            other._H = self
            self._H = other
        return self._H

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        if not self.adjoint:
            return self._forward(x)
        if self._adjoint is not None:
            return self._adjoint(x)
        # <y, A v> is linear in v, and its gradient at any v is A^H y.
        with torch.enable_grad():
            v = torch.zeros(
                self.oshape, dtype=x.dtype, device=x.device, requires_grad=True
            )
            out = self._forward(v)
            (grad,) = torch.autograd.grad(out, v, grad_outputs=x)
        return grad

    def __repr__(self) -> str:
        return f"{self.name}{'.H' if self.adjoint else ''}({tuple(self.ishape)} -> {tuple(self.oshape)})"  # noqa: E501
