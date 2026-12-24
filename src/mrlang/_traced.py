"""Encodings inside ``torch.compile``.

A network of one's own that calls ``A(x)``, ``A.H(y)`` or ``A.N(x)`` between its layers
stays one graph: the operator is a node of it, ``mrlang::apply``, with a rule for the
shape of its result and one for its gradient.  The operator itself is an input of the
graph, so another scan of the same size runs what is compiled already.

This is PyTorch's way for operators of its own kind (``torch.library.custom_op``) with
an object among their arguments (``torch._library.opaque_object``).  The second is new;
without it, and for operators whose weights are being learned, ``torch.compile`` stops
at an operator and goes on after it, which is slower and no less right.
"""

from __future__ import annotations

import operator
import weakref

import torch

from ._autograd import live

try:
    from torch._custom_class_base import CustomClassBase as _Base
    from torch._library.opaque_object import MemberType, register_custom_class
except ImportError:  # an older PyTorch
    _Base, register_custom_class = object, None

#: What is applied of an operator, and what its adjoint is.
_ADJOINT = {"A": "H", "H": "A", "N": "N", "M": "M"}
_HERMITIAN = {"A": "N", "H": "M", "N": None, "M": None}


class Handle(_Base):
    """An operator as an argument of a node.  It does not hold the operator: that would
    be a cycle, and its memory would wait for the garbage collector.  Once used it
    holds the description, for a gradient that is asked for later."""

    def __init__(self, op) -> None:
        self._op, self._bare = weakref.ref(op), None

    @property
    def op(self):
        found = self._op()
        return self._bare if found is None else found

    def part(self, which: str):
        op = self.op
        if self._bare is None:
            from ._linop import bare

            self._bare = bare(op)
        if which == "A":
            return op
        return op.H if which == "H" else op.N if which == "N" else op.H.N

    def shapes(self) -> list:
        return [tuple(self.op.ishape), tuple(self.op.oshape)]

    @property
    def fixed(self) -> bool:
        """Whether no derivative can reach what the operator is made of."""
        return not live(self.op)

    def asked(self) -> list:
        """What is compiled again when it changes."""
        return [*self.shapes(), self.fixed]


def _outside(handle: Handle, which: str, x: torch.Tensor | None = None):
    """What ``torch.compile`` leaves as it is: a part of an operator, or its values."""
    op = handle.part(which)
    return op if x is None else op(x)


def handle(op) -> Handle:
    """The one handle of ``op``."""
    if not hasattr(op, "_handle"):  # an operator made from another one
        op._handle = Handle(op)
    return op._handle


def part(op, which: str) -> Part:
    """Part ``which`` of an operator that ``torch.compile`` found in a network."""
    if hasattr(op, "_handle"):
        return Part(op._handle, which)
    return Part(torch.compiler.disable(handle)(op), which)


def plain(v):
    """The operator that ``v`` stands for, or ``v``."""
    return _outside(v.handle, v.which) if isinstance(v, Part) else v


if register_custom_class is not None:
    seen = {"fixed": MemberType.USE_REAL}
    register_custom_class(Handle, typ="symbolic", guard_fn=Handle.asked, members=seen)

    @torch.library.custom_op("mrlang::apply", mutates_args=())
    def _apply(x: torch.Tensor, op: Handle, part: str) -> torch.Tensor:
        return op.part(part)(x)

    @_apply.register_fake
    def _(x, op, part):
        a, b = getattr(op, "real_obj", op).shapes()
        given, made = {"A": (a, b), "H": (b, a), "N": (a, a), "M": (b, b)}[part]
        lead = x.dim() - len(given)
        if lead < 0 or tuple(x.shape[lead:]) != given:
            raise ValueError(f"an operator on {given} got {tuple(x.shape)}")
        double = x.dtype in (torch.complex128, torch.float64)
        dtype = torch.complex128 if double else torch.complex64
        return x.new_empty((*x.shape[:lead], *made), dtype=dtype)

    def _keep(ctx, inputs, output) -> None:
        ctx.op, ctx.part = inputs[1:]

    def _backward(ctx, grad):
        return _apply(grad, ctx.op, _ADJOINT[ctx.part]), None, None

    _apply.register_autograd(_backward, setup_context=_keep)


class Part:
    """What ``A.H`` and ``A.N`` are while ``torch.compile`` looks at a network.  Asked
    for anything but its values or another part, it is the operator itself."""

    def __init__(self, handle, which: str) -> None:
        self.handle, self.which = handle, which

    @property
    def H(self):
        return Part(self.handle, _ADJOINT[self.which])

    @property
    def N(self):
        if _HERMITIAN[self.which] is None:
            return torch.compiler.disable(_outside)(self.handle, self.which).N
        return Part(self.handle, _HERMITIAN[self.which])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if register_custom_class is not None and self.handle.fixed:
            return _apply(x, self.handle, self.which)
        return torch.compiler.disable(_outside)(self.handle, self.which, x)

    def __getattr__(self, name: str):
        if name in ("handle", "which"):  # while it is being copied
            raise AttributeError(name)
        return getattr(torch.compiler.disable(plain)(self), name)


def _algebra(how, turned: bool = False):
    def run(self, *args):
        me = torch.compiler.disable(plain)(self)
        return how(*args, me) if turned else how(me, *args)

    return run


for _name in ("matmul", "add", "sub", "mul", "truediv", "neg", "pow"):
    setattr(Part, f"__{_name}__", _algebra(getattr(operator, _name)))
for _name in ("matmul", "add", "sub", "mul"):
    setattr(Part, f"__r{_name}__", _algebra(getattr(operator, _name), turned=True))
