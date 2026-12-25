"""Operators written in PyTorch by the user, inside compiled compositions."""

from __future__ import annotations

import contextlib
import functools
import types
from collections.abc import Callable, Sequence

import torch

from ._autograd import recorded
from ._linop import LinearOperator


def _tensors(f, depth: int = 3):
    """The tensors a function reads that are not its arguments: of a module, of what
    it is bound to, of its closure, its defaults and the globals it names."""
    if isinstance(f, torch.Tensor):
        yield f
    elif depth and isinstance(f, torch.nn.Module):
        yield from f.parameters()
        yield from f.buffers()
    elif depth and isinstance(f, list | tuple):
        for v in f:
            yield from _tensors(v, depth - 1)
    elif depth and isinstance(f, dict):
        yield from _tensors(list(f.values()), depth)
    elif depth and isinstance(f, functools.partial):
        yield from _tensors([f.func, *f.args, *f.keywords.values()], depth)
    elif depth and isinstance(f, types.MethodType):
        yield from _tensors([f.__func__, f.__self__], depth)
    elif depth and isinstance(f, types.FunctionType):
        seen = [f.__defaults__, f.__kwdefaults__]
        for cell in f.__closure__ or ():
            with contextlib.suppress(ValueError):  # not filled yet
                seen.append(cell.cell_contents)
        seen += [f.__globals__.get(n) for n in f.__code__.co_names]
        for v in seen:
            yield from _tensors(v, depth - 1)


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

    Tensors that the functions close over get gradients too where they require one
    when the operator is made: those of a module, of an object's method bound to a
    module, of the closure and of the globals it names.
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
        if any(recorded(t) for f in (forward, adjoint) for t in _tensors(f)):
            self._live = True

    def _reversed(self) -> LinearOperator:
        return self._turned()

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

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        """PyTorch records the function itself."""
        if not self.adjoint:
            return self._forward(x)
        if self._adjoint is not None:
            return self._adjoint(x)
        v = torch.zeros(self.oshape, dtype=x.dtype, device=x.device, requires_grad=True)
        out = self._forward(v)
        return torch.autograd.grad(out, v, grad_outputs=x, create_graph=True)[0]

    def _name(self) -> str:
        return f"{self.name}{'.H' if self.adjoint else ''}"
