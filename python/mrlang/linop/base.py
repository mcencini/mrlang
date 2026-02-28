"""LinOp base class and operator algebra (compose, add, scale, adjoint)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class LinOp(ABC):
    """Abstract base class for linear operators.

    A linear operator maps tensors from a domain to a codomain via ``forward``
    and ``adjoint`` (transpose) operations.  Operator algebra is supported
    through ``__matmul__`` (compose), ``__add__`` (sum), ``__mul__``/``__rmul__``
    (scale), and the ``.H`` property (adjoint).

    Subclasses must implement :meth:`forward` and :meth:`adjoint`.
    """

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the operator to *x*."""

    @abstractmethod
    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the adjoint (transpose) of the operator to *x*."""

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the normal operator (A^H A) to *x*.

        The default implementation calls ``self.adjoint(self.forward(x))``.
        Subclasses may override for efficiency.
        """
        return self.adjoint(self.forward(x))

    # ------------------------------------------------------------------
    # Operator algebra
    # ------------------------------------------------------------------

    @property
    def H(self) -> LinOp:
        """Return the adjoint operator."""
        return AdjointLinOp(self)

    def __matmul__(self, other: LinOp) -> LinOp:
        """Compose two operators: ``(A @ B)(x) == A(B(x))``."""
        if not isinstance(other, LinOp):
            return NotImplemented
        return ComposeLinOp(self, other)

    def __add__(self, other: LinOp) -> LinOp:
        """Sum two operators: ``(A + B)(x) == A(x) + B(x)``."""
        if not isinstance(other, LinOp):
            return NotImplemented
        return SumLinOp(self, other)

    def __mul__(self, scalar: float | complex) -> LinOp:
        """Scale the operator: ``(a * A)(x) == a * A(x)``."""
        return ScaledLinOp(self, scalar)

    def __rmul__(self, scalar: float | complex) -> LinOp:
        return ScaledLinOp(self, scalar)


# ------------------------------------------------------------------
# Algebra helpers
# ------------------------------------------------------------------


class AdjointLinOp(LinOp):
    """Adjoint of a :class:`LinOp`."""

    def __init__(self, op: LinOp) -> None:
        self._op = op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._op.adjoint(x)

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._op.forward(x)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return self._op.forward(self._op.adjoint(x))

    @property
    def H(self) -> LinOp:
        return self._op


class ComposeLinOp(LinOp):
    """Composition ``A @ B``."""

    def __init__(self, A: LinOp, B: LinOp) -> None:
        self._A = A
        self._B = B

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._A.forward(self._B.forward(x))

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._B.adjoint(self._A.adjoint(x))


class SumLinOp(LinOp):
    """Element-wise sum ``A + B``."""

    def __init__(self, A: LinOp, B: LinOp) -> None:
        self._A = A
        self._B = B

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._A.forward(x) + self._B.forward(x)

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._A.adjoint(x) + self._B.adjoint(x)


class ScaledLinOp(LinOp):
    """Scaled operator ``alpha * A``."""

    def __init__(self, op: LinOp, alpha: float | complex) -> None:
        self._op = op
        self._alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._alpha * self._op.forward(x)

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        alpha_conj = (
            self._alpha.conjugate() if isinstance(self._alpha, complex) else self._alpha
        )
        return alpha_conj * self._op.adjoint(x)
