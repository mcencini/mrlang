# ruff: noqa: B023, E501, F821, UP038
"""General purpose leaf operators."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from ._base import Linop, ShapeError, _as_shape
from ._indexing import gather_last, scatter_add_last

__all__ = [
    "Identity",
    "Diagonal",
    "Sampling",
    "FiniteDifference",
    "Reshape",
    "Permute",
    "Stack",
    "Custom",
]


class Identity(Linop):
    """Identity on tensors with trailing shape ``shape``."""

    opname = "identity"
    unitary = True

    def __init__(self, shape):
        super().__init__(shape, shape)

    def _apply(self, x):
        return x

    _adjoint = _apply
    _normal = _apply

    def _adjoint_leaf(self):
        return self


class Diagonal(Linop):
    """Pointwise multiplication by ``weights``.

    Parameters
    ----------
    weights : torch.Tensor
        Multiplier.  It must broadcast against ``ishape``.
    ishape : sequence of int, optional
        Input shape.  Defaults to ``weights.shape``.

    Notes
    -----
    When ``weights`` has more axes than ``ishape`` (for example coil
    sensitivities of shape ``(coils, y, x)`` applied to an image ``(y, x)``)
    the output gains those axes and the adjoint sums over them.
    """

    opname = "diagonal"
    has_fast_normal = True

    def __init__(self, weights: torch.Tensor, ishape=None):
        weights = torch.as_tensor(weights)
        ishape = tuple(weights.shape) if ishape is None else _as_shape(ishape)
        try:
            oshape = tuple(torch.broadcast_shapes(tuple(weights.shape), ishape))
        except RuntimeError as exc:
            raise ShapeError(
                f"weights of shape {tuple(weights.shape)} do not broadcast "
                f"against {ishape}"
            ) from exc
        super().__init__(ishape, oshape)
        self.weights = weights
        # Axes of the output that the input does not have (or has with size 1).
        pad = len(oshape) - len(ishape)
        padded = (1,) * pad + ishape
        self._sum_axes = tuple(
            i - len(oshape)
            for i, (a, b) in enumerate(zip(padded, oshape, strict=False))
            if a != b
        )
        self._drop = pad

    def _attrs(self):
        return {"dtype": str(self.weights.dtype).replace("torch.", "")}

    def _apply(self, x):
        if self._drop:
            x = x.reshape(
                x.shape[: x.ndim - len(self.ishape)] + (1,) * self._drop + self.ishape
            )
        return x * self.weights

    def _reduce(self, y):
        if self._sum_axes:
            y = y.sum(dim=self._sum_axes, keepdim=True)
        if self._drop or self._sum_axes:
            y = y.reshape(y.shape[: y.ndim - len(self.oshape)] + self.ishape)
        return y

    def _adjoint(self, y):
        return self._reduce(y * self.weights.conj())

    def _normal(self, x):
        w2 = self.weights.real**2 + self.weights.imag**2
        if self._sum_axes or self._drop:
            w2 = w2.expand(self.oshape)
            if self._sum_axes:
                w2 = w2.sum(dim=self._sum_axes, keepdim=True)
            w2 = w2.reshape(self.ishape)
        return x * w2

    def _adjoint_leaf(self):
        if self.ishape == self.oshape:
            return Diagonal(self.weights.conj(), self.ishape)
        return None


class Sampling(Linop):
    """Pick the entries of the last ``len(ishape)`` axes listed in ``index``.

    Parameters
    ----------
    index : torch.Tensor
        1D integer tensor of flat (C-order) indices into ``ishape``.
    ishape : sequence of int
        Input shape.

    The adjoint scatters the samples back, adding duplicates.
    """

    opname = "sampling"

    def __init__(self, index: torch.Tensor, ishape):
        index = torch.as_tensor(index, dtype=torch.long).reshape(-1)
        ishape = _as_shape(ishape)
        super().__init__(ishape, (index.numel(),))
        self.index = index

    def _apply(self, x):
        flat = x.reshape(x.shape[: x.ndim - len(self.ishape)] + (-1,))
        return gather_last(flat, self.index)

    def _adjoint(self, y):
        batch = y.shape[:-1]
        size = 1
        for s in self.ishape:
            size *= s
        out = torch.zeros(batch + (size,), dtype=y.dtype, device=y.device)
        return scatter_add_last(out, self.index, y).reshape(batch + self.ishape)


class FiniteDifference(Linop):
    """Periodic forward differences along ``axes``, stacked on a new axis.

    The output has shape ``(len(axes), *ishape)``.  With several axes this is
    the discrete gradient used by total variation.
    """

    opname = "finite_difference"

    def __init__(self, ishape, axes: Sequence[int] = (-1,)):
        ishape = _as_shape(ishape)
        axes = tuple(int(a) for a in axes)
        for a in axes:
            if not -len(ishape) <= a < 0:
                raise ValueError("axes must be negative and index into ishape")
        super().__init__(ishape, (len(axes),) + ishape)
        self.axes = axes

    def _attrs(self):
        return {"axes": self.axes}

    def _apply(self, x):
        return torch.stack(
            [torch.roll(x, -1, a) - x for a in self.axes], dim=-len(self.oshape)
        )

    def _adjoint(self, y):
        parts = y.unbind(dim=-len(self.oshape))
        out = None
        for a, p in zip(self.axes, parts, strict=False):
            term = torch.roll(p, 1, a) - p
            out = term if out is None else out + term
        return out


class Reshape(Linop):
    """Reshape the trailing ``ishape`` axes to ``oshape``."""

    opname = "reshape"
    unitary = True

    def __init__(self, oshape, ishape):
        super().__init__(ishape, oshape)

    def _apply(self, x):
        return x.reshape(x.shape[: x.ndim - len(self.ishape)] + self.oshape)

    def _adjoint(self, y):
        return y.reshape(y.shape[: y.ndim - len(self.oshape)] + self.ishape)


class Permute(Linop):
    """Permute the trailing axes: output axis ``i`` is input axis ``perm[i]``."""

    opname = "permute"
    unitary = True

    def __init__(self, ishape, perm: Sequence[int]):
        ishape = _as_shape(ishape)
        perm = tuple(int(p) % len(ishape) for p in perm)
        if sorted(perm) != list(range(len(ishape))):
            raise ValueError("perm must be a permutation of the axes of ishape")
        super().__init__(ishape, tuple(ishape[p] for p in perm))
        self.perm = perm
        inv = [0] * len(perm)
        for i, p in enumerate(perm):
            inv[p] = i
        self._inv = tuple(inv)

    def _attrs(self):
        return {"perm": self.perm}

    @staticmethod
    def _run(x, perm):
        lead = x.ndim - len(perm)
        return x.permute(tuple(range(lead)) + tuple(lead + p for p in perm))

    def _apply(self, x):
        return self._run(x, self.perm)

    def _adjoint(self, y):
        return self._run(y, self._inv)


class Stack(Linop):
    """Apply several operators to the same input and stack the outputs.

    All operators must share ``ishape`` and ``oshape``; the output is
    ``(len(ops), *oshape)``.
    """

    opname = "stack"

    def __init__(self, ops: Sequence[Linop]):
        ops = list(ops)
        for op in ops[1:]:
            if op.ishape != ops[0].ishape or op.oshape != ops[0].oshape:
                raise ShapeError(f"cannot stack {ops[0]!r} and {op!r}")
        super().__init__(ops[0].ishape, (len(ops),) + ops[0].oshape)
        self.ops = ops

    @property
    def children(self):
        return tuple(self.ops)

    def _with_children(self, children):
        return Stack(children)

    def _apply(self, x):
        return torch.stack([op._apply(x) for op in self.ops], dim=-len(self.oshape))

    def _adjoint(self, y):
        parts = y.unbind(dim=-len(self.oshape))
        out = self.ops[0]._adjoint(parts[0])
        for op, p in zip(self.ops[1:], parts[1:], strict=False):
            out = out + op._adjoint(p)
        return out


class Custom(Linop):
    """Opaque operator defined by a pair of callables.

    The compiler never looks inside and assumes nothing beyond linearity.
    Use it for kernels that live outside mrlang (a learned operator, a
    vendor library).

    Parameters
    ----------
    forward, adjoint : callable
        ``forward(x)`` and ``adjoint(y)`` on tensors.
    ishape, oshape : sequence of int
    name : str
        Label shown in plans.
    unitary : bool
        Declare only when proven.
    """

    opname = "custom"

    def __init__(
        self,
        forward: Callable[[torch.Tensor], torch.Tensor],
        adjoint: Callable[[torch.Tensor], torch.Tensor],
        ishape,
        oshape,
        name: str = "custom",
        unitary: bool = False,
    ):
        super().__init__(ishape, oshape)
        self._forward_fn = forward
        self._adjoint_fn = adjoint
        self.name = name
        self.unitary = bool(unitary)

    def _attrs(self):
        return {"name": self.name}

    def _apply(self, x):
        return self._forward_fn(x)

    def _adjoint(self, y):
        return self._adjoint_fn(y)
