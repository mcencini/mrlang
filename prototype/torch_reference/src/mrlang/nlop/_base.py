"""Nonlinear operator base classes."""

from __future__ import annotations

from collections.abc import Callable

import torch

from mrlang.linop._base import Linop, _as_shape

__all__ = ["Nlop", "Function"]


class _Jacobian(Linop):
    """Jacobian of ``fn`` at ``x0`` by automatic differentiation.

    ``apply`` is a forward-mode Jacobian-vector product and ``adjoint`` a
    reverse-mode vector-Jacobian product.  For maps that are not
    holomorphic (for example real parameters to a complex signal) the
    Jacobian is real-linear, and ``adjoint`` is its adjoint for the real
    inner product ``Re <a, b>``; that is what gradient-based solvers need.
    """

    opname = "jacobian"

    def __init__(self, fn, x0, ishape, oshape):
        super().__init__(ishape, oshape)
        self._fn = fn
        self.x0 = x0.detach()

    def _apply(self, dx):
        return torch.func.jvp(self._fn, (self.x0,), (dx,))[1]

    def _adjoint(self, dy):
        _, pullback = torch.func.vjp(self._fn, self.x0)
        return pullback(dy)[0]


class Nlop:
    """A nonlinear map from trailing shape ``ishape`` to ``oshape``.

    Subclasses implement :meth:`_apply` with differentiable PyTorch
    operations.  :meth:`linearize` then works automatically; override it
    when an analytic Jacobian is available.
    """

    opname = "nlop"

    def __init__(self, ishape, oshape):
        self.ishape = _as_shape(ishape)
        self.oshape = _as_shape(oshape)

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape) != self.ishape:
            raise ValueError(
                f"{self!r}: input has shape {tuple(x.shape)}, expected {self.ishape}"
            )
        return self._apply(x)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.apply(x)

    def linearize(self, x: torch.Tensor) -> Linop:
        """The Jacobian at ``x`` as a linear operator."""
        return _Jacobian(self._apply, x, self.ishape, self.oshape)

    def __rmatmul__(self, other):
        if isinstance(other, Linop):
            return _LinearAfter(other, self)
        return NotImplemented

    def __repr__(self):
        return f"<{self.opname} {self.ishape} -> {self.oshape}>"


class _LinearAfter(Nlop):
    """``A @ F``: a linear operator applied to the output of a nonlinear one."""

    opname = "linear_after_nlop"

    def __init__(self, A: Linop, F: Nlop):
        if A.ishape != F.oshape:
            raise ValueError(f"cannot compose {A!r} with {F!r}")
        super().__init__(F.ishape, A.oshape)
        self.A = A
        self.F = F

    def _apply(self, x):
        return self.A._apply(self.F._apply(x))

    def linearize(self, x):
        return self.A @ self.F.linearize(x)


class Function(Nlop):
    """Wrap a differentiable callable as a nonlinear operator.

    Parameters
    ----------
    fn : callable
        ``fn(x)`` built from differentiable PyTorch operations.
    ishape, oshape : sequence of int
    name : str
    """

    def __init__(self, fn: Callable, ishape, oshape, name: str = "function"):
        super().__init__(ishape, oshape)
        self._fn = fn
        self.opname = name

    def _apply(self, x):
        return self._fn(x)
