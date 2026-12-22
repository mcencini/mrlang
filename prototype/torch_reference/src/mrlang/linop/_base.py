# ruff: noqa: B023, E501, F821, UP038
"""Linear operator base class and the structural nodes of the operator graph.

A :class:`Linop` is a *description* of a linear map between two tensor
spaces.  Composing operators with ``@``, ``+``, ``*`` and ``.H`` builds a
small graph of structural nodes (:class:`Compose`, :class:`Sum`,
:class:`Scale`, :class:`Adjoint`) over leaf operators.  Nothing is computed
until the operator is applied to a tensor.  The graph is what
:mod:`mrlang.compiler` inspects and rewrites.

Shape convention
----------------
``ishape`` and ``oshape`` describe the *trailing* axes of the input and
output.  Any number of leading batch axes is accepted and preserved, unless
an operator documents otherwise.
"""

from __future__ import annotations

import copy
import numbers
from collections.abc import Sequence

import torch

__all__ = [
    "Linop",
    "Compose",
    "Sum",
    "Scale",
    "Adjoint",
    "Normal",
]


def _as_shape(shape) -> tuple[int, ...]:
    if isinstance(shape, numbers.Integral):
        return (int(shape),)
    return tuple(int(s) for s in shape)


class ShapeError(ValueError):
    """Raised when operators or tensors with incompatible shapes are combined."""


class Linop:
    """A linear map from tensors with trailing shape ``ishape`` to ``oshape``.

    Subclasses implement :meth:`_apply` and :meth:`_adjoint`, and may
    override :meth:`_normal` when ``A.H @ A`` has a cheaper form.

    Attributes
    ----------
    ishape, oshape : tuple of int
        Trailing input and output shapes.
    unitary : bool
        ``True`` only when both ``A.H @ A`` and ``A @ A.H`` are the identity.
        The compiler relies on this flag, so set it only when it is proven.
    """

    #: Short lower-case name used in plans and IR dumps.
    opname: str = "linop"
    unitary: bool = False

    def __init__(self, ishape, oshape):
        self.ishape = _as_shape(ishape)
        self.oshape = _as_shape(oshape)

    # ------------------------------------------------------------------
    # To be implemented by subclasses
    # ------------------------------------------------------------------
    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _normal(self, x: torch.Tensor) -> torch.Tensor:
        return self._adjoint(self._apply(x))

    #: Set to ``True`` by subclasses whose ``_normal`` is cheaper than
    #: ``adjoint(apply(x))``.  Reported in plans.
    has_fast_normal: bool = False

    def _adjoint_leaf(self) -> Linop | None:
        """Return an equivalent *leaf* operator for the adjoint, if one exists.

        Used by the canonicalisation pass.  The default (``None``) keeps a
        generic :class:`Adjoint` node.
        """
        return None

    def _attrs(self) -> dict:
        """Extra attributes shown in plans and IR dumps."""
        return {}

    # ------------------------------------------------------------------
    # Graph structure
    # ------------------------------------------------------------------
    @property
    def children(self) -> tuple[Linop, ...]:
        return ()

    def _with_children(self, children: Sequence[Linop]) -> Linop:
        if children:
            raise ValueError(f"{type(self).__name__} is a leaf operator")
        return self

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    def _check(self, x: torch.Tensor, shape: tuple[int, ...], what: str) -> None:
        n = len(shape)
        got = tuple(x.shape[x.ndim - n :]) if n <= x.ndim else tuple(x.shape)
        if got != shape:
            raise ShapeError(
                f"{self!r}: {what} has trailing shape {tuple(x.shape)}, "
                f"expected (..., {', '.join(map(str, shape))})"
            )

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the forward operator."""
        self._check(x, self.ishape, "input")
        return self._apply(x)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Apply the adjoint operator."""
        self._check(y, self.oshape, "adjoint input")
        return self._adjoint(y)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``A.H @ A``, through a specialised path when there is one."""
        self._check(x, self.ishape, "input")
        return self._normal(x)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.apply(x)

    # ------------------------------------------------------------------
    # Algebra
    # ------------------------------------------------------------------
    @property
    def H(self) -> Linop:
        """Adjoint operator."""
        return Adjoint(self)

    @property
    def N(self) -> Linop:
        """Normal operator ``A.H @ A`` (as a graph; see :class:`Normal`)."""
        return Compose([self.H, self])

    def __matmul__(self, other):
        if isinstance(other, Linop):
            return Compose([self, other])
        # Linop @ Nlop is handled by Nlop.__rmatmul__.
        return NotImplemented

    def __add__(self, other):
        if isinstance(other, Linop):
            return Sum([self, other])
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, Linop):
            return Sum([self, Scale(other, -1.0)])
        return NotImplemented

    def __neg__(self):
        return Scale(self, -1.0)

    def __mul__(self, scalar):
        if isinstance(scalar, numbers.Number):
            return Scale(self, scalar)
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        if isinstance(scalar, numbers.Number):
            return Scale(self, 1.0 / scalar)
        return NotImplemented

    # ------------------------------------------------------------------
    # Resources and devices
    # ------------------------------------------------------------------
    def __copy__(self):
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new

    def to(self, *args, **kwargs) -> Linop:
        """Return a copy whose tensors were moved with ``tensor.to(...)``.

        Only floating point and complex tensors follow a dtype change;
        integer index tables only follow the device.
        """
        memo: dict[int, object] = {}
        return _move(self, memo, args, kwargs)

    @property
    def device(self) -> torch.device | None:
        """Device of the first tensor held by this operator graph, if any."""
        for t in _tensors(self, set()):
            return t.device
        return None

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def plan(self):
        """Compile with the default pipeline and return the report."""
        from mrlang import compiler

        return compiler.compile(self).explain()

    def __repr__(self) -> str:
        return f"<{self.opname} {self.ishape} -> {self.oshape}>"


# ----------------------------------------------------------------------
# Device movement helpers
# ----------------------------------------------------------------------
def _move_value(value, memo, args, kwargs):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex():
            return value.to(*args, **kwargs)
        device = kwargs.get("device")
        for a in args:
            if isinstance(a, (str, torch.device)):
                device = a
        return value if device is None else value.to(device)
    if isinstance(value, Linop):
        return _move(value, memo, args, kwargs)
    if isinstance(value, (list, tuple)):
        moved = [_move_value(v, memo, args, kwargs) for v in value]
        return type(value)(moved)
    return value


def _move(op: Linop, memo, args, kwargs) -> Linop:
    if id(op) in memo:
        return memo[id(op)]
    new = copy.copy(op)
    memo[id(op)] = new
    for key, value in list(vars(op).items()):
        setattr(new, key, _move_value(value, memo, args, kwargs))
    return new


def _tensors(op: Linop, seen: set):
    if id(op) in seen:
        return
    seen.add(id(op))
    for value in vars(op).values():
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, Linop):
            yield from _tensors(value, seen)
        elif isinstance(value, (list, tuple)):
            for v in value:
                if isinstance(v, torch.Tensor):
                    yield v
                elif isinstance(v, Linop):
                    yield from _tensors(v, seen)


# ----------------------------------------------------------------------
# Structural nodes
# ----------------------------------------------------------------------
class Compose(Linop):
    """``ops[0] @ ops[1] @ ... @ ops[-1]`` (the last operator is applied first)."""

    opname = "compose"

    def __init__(self, ops: Sequence[Linop]):
        ops = list(ops)
        if not ops:
            raise ValueError("Compose needs at least one operator")
        for left, right in zip(ops[:-1], ops[1:], strict=False):
            if left.ishape != right.oshape:
                raise ShapeError(
                    f"cannot compose {left!r} with {right!r}: "
                    f"{right.oshape} does not match {left.ishape}"
                )
        super().__init__(ops[-1].ishape, ops[0].oshape)
        self.ops = ops

    @property
    def children(self):
        return tuple(self.ops)

    def _with_children(self, children):
        return Compose(children)

    def _apply(self, x):
        for op in reversed(self.ops):
            x = op._apply(x)
        return x

    def _adjoint(self, y):
        for op in self.ops:
            y = op._adjoint(y)
        return y


class Sum(Linop):
    """``ops[0] + ops[1] + ...``; all terms share ``ishape`` and ``oshape``."""

    opname = "sum"

    def __init__(self, ops: Sequence[Linop]):
        ops = list(ops)
        if not ops:
            raise ValueError("Sum needs at least one operator")
        for op in ops[1:]:
            if op.ishape != ops[0].ishape or op.oshape != ops[0].oshape:
                raise ShapeError(f"cannot add {ops[0]!r} and {op!r}")
        super().__init__(ops[0].ishape, ops[0].oshape)
        self.ops = ops

    @property
    def children(self):
        return tuple(self.ops)

    def _with_children(self, children):
        return Sum(children)

    def _apply(self, x):
        out = self.ops[0]._apply(x)
        for op in self.ops[1:]:
            out = out + op._apply(x)
        return out

    def _adjoint(self, y):
        out = self.ops[0]._adjoint(y)
        for op in self.ops[1:]:
            out = out + op._adjoint(y)
        return out


class Scale(Linop):
    """``scalar * op``."""

    opname = "scale"

    def __init__(self, op: Linop, scalar):
        super().__init__(op.ishape, op.oshape)
        self.op = op
        self.scalar = complex(scalar) if isinstance(scalar, complex) else float(scalar)

    @property
    def children(self):
        return (self.op,)

    def _with_children(self, children):
        (op,) = children
        return Scale(op, self.scalar)

    def _attrs(self):
        return {"scalar": self.scalar}

    def _apply(self, x):
        return self.op._apply(x) * self.scalar

    def _adjoint(self, y):
        s = self.scalar
        return self.op._adjoint(y) * (s.conjugate() if isinstance(s, complex) else s)


class Adjoint(Linop):
    """Adjoint of ``op``.  ``Adjoint(Adjoint(A))`` is ``A`` itself."""

    opname = "adjoint"

    def __new__(cls, op: Linop):
        if type(op) is Adjoint:
            return op.op
        return super().__new__(cls)

    def __init__(self, op: Linop):
        super().__init__(op.oshape, op.ishape)
        self.op = op

    @property
    def unitary(self):
        return self.op.unitary

    @property
    def children(self):
        return (self.op,)

    def _with_children(self, children):
        (op,) = children
        return Adjoint(op)

    def _apply(self, x):
        return self.op._adjoint(x)

    def _adjoint(self, y):
        return self.op._apply(y)


class Normal(Linop):
    """``op.H @ op`` applied through ``op._normal``.

    Created by the compiler when it recognises ``A.H @ A`` on the same
    operator instance.  The result is self-adjoint.
    """

    opname = "normal"

    def __init__(self, op: Linop):
        super().__init__(op.ishape, op.ishape)
        self.op = op

    @property
    def children(self):
        return (self.op,)

    def _with_children(self, children):
        (op,) = children
        return Normal(op)

    def _attrs(self):
        return {"fast": bool(self.op.has_fast_normal)}

    def _adjoint_leaf(self):
        return self

    def _apply(self, x):
        return self.op._normal(x)

    _adjoint = _apply
