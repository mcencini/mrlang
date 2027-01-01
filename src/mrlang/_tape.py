"""A step of a proximal solver written once: run in C++, with its gradient.

A block (``_blocks.py``) describes its step to a *tape*: apply an operator,
combine vectors, a proximal step, a linear solve.  ``Native`` collects what it is
told and runs it as one list in C++ (``runtime/layers.h``), and one node of
PyTorch's graph.  The gradient is not written by hand for each solver: every
operation has a transpose, and the backward pass is their list, from last to
first.  It keeps only what the transposes read, which for most steps is one
array for each prior.  The list itself, its transpose, the passes it needs and the
memory of its arrays are made in C++ too (``runtime/common/list.h``).

A prior that C++ does not know, such as a network, ends the list where a gradient is
recorded: it is an ordinary PyTorch module between two of them, with a graph of its
own.  Steps that nobody differentiates call it from inside their list (``Called``).

``Plain`` runs the same description with PyTorch, one operation after another:
the reference for the tests, and the fallback where a derivative reaches what an
operator is made of, in forward mode, and for real arrays.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import math
import threading
import time
import types
import weakref
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch.autograd import forward_ad as fwAD

from . import _call, _native, _places, _stream
from ._autograd import Once, live, recorded, unseen
from ._carried import WITHIN
from ._field import Strained
from ._infimal import Pair, _Symbol
from ._linop import (
    Gradient,
    LinearOperator,
    _Adjoint,
    _Divergence,
    bare,
    real_images,
)
from ._real import norm
from ._solvers import _penalised

RUN, SUM, SHRINK, CLAMP, TANGENT, MASK, DOT, SOLVE = range(8)
LIFT, DROP, SWEEP, NORM = range(8, 12)
MOVED = -7  # of ``When`` in runtime/common/ops.h
STEP = 16
PROX = -1  # a proximal step that PyTorch runs: in a ``Listing`` only
IMAGE, FIELD = 1, 2  # what a LIFT starts from
SMALL = 1 << 21  # entries of an image whose plans its operator keeps
PLANS = 64  # of one operator, or one run
ALONE: dict = {}  # the plans of lists without an operator, which hold no arrays
NORMAL = "normal"  # the mark of ``A^H A``: another handle on it is the same
ONE = (1.0, -1)  # a coefficient: a number, times a scalar by its number or -1


#: Whether a prior runs that a list called.
_CALLING = contextvars.ContextVar("mrlang_calling", default=False)


class Halves:
    """The layouts of a shrinkage in two parts: the second begins at entry
    ``split``, with ``ratio`` times the threshold."""

    def __init__(self, first, second, split: int, ratio: float) -> None:
        self.first, self.second, self.split, self.ratio = first, second, split, ratio

    def __bytes__(self) -> bytes:
        rest = f"{self.split} {self.ratio}".encode()
        return bytes(self.first) + bytes(self.second) + rest


class Slanted:
    """The derivative of a shrinkage at a point, or of one in two parts (``Halves``),
    as a shrinkage: ``priors.Tangent``."""

    def __init__(self, parts: Sequence, shapes: Sequence) -> None:
        layouts = [_native.layout_of(p, s) for p, s in zip(parts, shapes, strict=True)]
        self.first, self.second = (*layouts, None)[:2]
        self.points = [p.kept for p in parts]
        self.known = None not in layouts and all(
            p.shape == tuple(s) and p.kept.is_contiguous()
            for p, s in zip(parts, shapes, strict=True)
        )
        #: Of what the entries of each are multiples if it is in halves, or 0.
        self.units = [p.unit for p in parts]
        self.split = math.prod(shapes[0]) if len(parts) > 1 else 0
        #: A weight of zero has no ratio to it.
        self.weight = max(parts[0].weight, 1e-30)
        self.ratio = parts[-1].weight / self.weight

    def __bytes__(self) -> bytes:
        places = [(p.data_ptr(), self.ratio) for p in self.points]
        layouts = [bytes(x) for x in (self.first, self.second) if x is not None]
        return b"".join(layouts) + repr((places, self.units)).encode()


def compiled(prior, shape, pairs: bool = False) -> tuple[int, object] | None:
    """The kind of a prior's proximal step in C++ and the layout of its
    magnitudes; None where PyTorch runs it.  ``pairs``: see ``Native.pairs``."""
    from . import priors as P

    kind = type(prior)
    if kind is P.L2:
        return SUM, None
    if kind is P.NonNegative:
        return CLAMP, None
    if kind in (P.L1, P.TotalVariation):
        layout = _native.layout_of(prior, shape, pairs)
        return None if layout is None else (SHRINK, layout)
    if kind is P.TotalGeneralizedVariation:
        each = _native.pieces(prior, shape)
        layouts = [_native.layout(part, p.joint_axes) for _, part, p in each]
        if None in layouts:
            return None
        a, b = prior.alpha
        return SHRINK, Halves(*layouts, each[1][0], b / a)
    if kind in (P.Tangent, P.Parts):
        each = _native.pieces(prior, shape) or [(0, shape, prior)]
        priors = [p for *_, p in each]
        whole = sum(math.prod(part) for _, part, _ in each) == math.prod(shape)
        if len(each) > 2 or not whole or any(type(p) is not P.Tangent for p in priors):
            return None
        found = Slanted(priors, [part for _, part, _ in each])
        return (SHRINK, found) if found.known else None
    return None


class Stepped:
    """A prior whose proximal step is a function of C++ with a memory of its own to
    work in, such as that of a wavelet transform: one operation of a list."""

    def __init__(self, prior, shape) -> None:
        self.prior, self.shape = prior, tuple(shape)
        self.room = _native.coefficients(prior, self.shape) or ()
        #: Whether the weight is part of the step's length, so that it can be learned.
        self.alone = _alone(prior)

    def strength(self):
        return self.prior._strengths(self.shape) if self.alone else 1.0

    def behind(self, device) -> tuple[int, ...] | None:
        """The shape of the array that its derivative works in, or None: there is
        none in C++."""
        from . import priors as P

        if not self.alone:
            return None
        if type(self.prior) is P.Wavelet:  # where it is taken, and the gradient
            return 2, *self.room
        return self.prior._derived(self.shape, device)

    def made(self, pool, room: int, ahead: bool = False) -> _native.ProxStep:
        """``ahead``: its derivative is applied, not that one's transpose."""
        from . import priors as P

        # Its random shifts are drawn as it runs.
        how = {"skip": True, "coefficients": room}
        step = _native.ProxStep(self.prior, self.shape, pool, **how)
        if self.alone:
            step.c.weight = 1.0
        if ahead and type(self.prior) is P.Wavelet:
            step.c.ahead = 1
        elif ahead and not self.prior._self_adjoint(self.shape):
            name = type(self.prior).__name__
            raise NotImplementedError(
                f"{name}: a block gives only a part of what it reads"
            )
        return step


class Called:
    """A proximal step that Python runs in the middle of a list, such as that of a
    network.  Whose it is belongs to the run: another step of the same list may have
    another prior."""

    def __init__(self, shape) -> None:
        self.shape = tuple(shape)

    def made(self, pool, room: int, ahead: bool = False) -> _native.ProxStep:
        return _native.ProxStep(_nobody, self.shape, pool)


def _nobody(v, step):
    raise AssertionError("a list ran a step of Python's without its prior")


def _alone(prior) -> bool:
    from . import priors as P

    return type(prior) in P.STEPS


def _facts(prior, shape) -> tuple | None:
    """What tells such a step from others, or None: it is none."""
    from . import priors as P

    if _alone(prior):
        return (id(prior), prior.randshift)
    if type(prior) is P.Slope:
        return (id(prior),)
    if type(prior) is P.Box and not torch.is_grad_enabled():
        limits = prior.low, prior.high
        if all(
            isinstance(v, torch.Tensor)
            and v.layout == torch.strided
            and not v.requires_grad
            for v in limits
        ) and any(v.dim() for v in limits):
            # The program borrows the two views. A replacement, resize or
            # transpose needs fresh pointers and strides. Values stay live.
            return tuple((id(v), v.data_ptr(), v.shape, v.stride()) for v in limits)
    if (flat := _native.pieces(prior, shape)) is None:
        return None
    return _each_of(p for _, _, p in flat)


def _each_of(priors) -> tuple:
    from . import priors as P

    return tuple(
        (
            _each_of(p.priors)
            if type(p) is P.Average
            else (
                *(id(p), _native.plain(getattr(p, "weight", 0.0))),
                getattr(p, "randshift", 0),
            )
        )
        for p in priors
    )


def _counts(t: torch.Tensor) -> tuple[int, int]:
    """How many hold a tensor, and its memory, in PyTorch's own books."""
    memory = t.untyped_storage()
    return t._use_count(), torch._C._storage_Use_Count(memory._cdata)


try:
    _ALONE = _counts(torch.empty(1))
except (AttributeError, TypeError, RuntimeError):  # PyTorch's own, and may go
    _ALONE = None


def _less_one(counts):
    return counts[0] - 1, counts[1]


def _reads(prior) -> bool:
    """Whether the proximal step leaves alone what it is given (``_only_reads``)."""
    reads = getattr(prior, "_only_reads", None)
    return reads is not None and reads()


def alone(t: torch.Tensor) -> bool:
    """Whether nothing but Python's one object refers to ``t`` or its memory: no
    view, no graph that saved it, no other place its gradient goes to."""
    if _ALONE is None or t.is_conj() or not t.is_contiguous() or _stream.leaving(t):
        return False
    if t.numel() * t.element_size() != t.untyped_storage().nbytes():
        return False
    holders, seen = _ALONE
    if t._is_view():  # of what a function returned, which has nobody else either
        return _counts(t) == (holders, seen + 1) == _less_one(_counts(t._base))
    return _counts(t) == _ALONE


class Moving(float):
    """A number that is another one in another turn of the same list: a zero or a one
    is none to the list."""

    def _with(name):  # noqa: N805
        def run(self, *others):
            return Moving(getattr(float, name)(self, *others))

        return run

    __add__, __radd__ = _with("__add__"), _with("__radd__")
    __sub__, __rsub__ = _with("__sub__"), _with("__rsub__")
    __mul__, __rmul__ = _with("__mul__"), _with("__rmul__")
    __truediv__, __rtruediv__ = _with("__truediv__"), _with("__rtruediv__")
    __neg__ = _with("__neg__")
    del _with


def fixed(c) -> bool:
    """Whether a coefficient is the same number in every turn."""
    return isinstance(c, float) and not isinstance(c, Moving)


class LinearSolve:
    """The linear system of a step, ``normal + rho sum_j G_j^H G_j``, and how
    it is solved: ``iters`` conjugate gradient steps, or fewer to ``tol``, or to
    ``drop`` times the residual that they begin with.  ``few``: a
    ``_places.Places`` for a few places of the image at a time, False for all at
    once, or None: whatever suits the operator."""

    def __init__(
        self,
        G,
        iters: int = 10,
        tol: float = 1e-5,
        precond=None,
        drop: float = 0.0,
        few=None,
    ) -> None:
        self.given = tuple(G)
        #: Those of the priors, of an infimal convolution both; G has what the
        #: image sees: of one with a field, or of the two of a ``Pair``.
        flat = [(g.first, g.second) if type(g) is Pair else (g,) for g in G]
        self.transforms = tuple(g for some in flat for g in some)
        #: By the number of the first of them.
        self.pairs = {
            sum(map(len, flat[:i])): g for i, g in enumerate(G) if type(g) is Pair
        }
        self.G = tuple(g.gradient if type(g) is Strained else g for g in G)
        self.iters, self.tol, self.precond = iters, tol, precond
        self.drop, self.few = drop, few
        self.terms = [g.N for g in self.G if g is not None]
        self.identities = sum(g is None for g in self.G)
        some = [g for g in self.G if g is not None]
        self.operators = [g.N if type(g) is Pair else g for g in some]

    def key(self) -> tuple:
        """The same for systems that are, as long as their operators live."""
        parts = tuple(map(id, (*self.given, self.precond)))
        return parts, self.iters, self.tol, self.drop, id(self.few)

    def __repr__(self) -> str:
        return f"LinearSolve(iters={self.iters}, tol={self.tol:g})"


# --- with PyTorch ---------------------------------------------------------------------


class Plain:
    """The operations of a step, each done at once by PyTorch."""

    def __init__(self, normal) -> None:
        self._normal = normal

    def sum(self, *terms):
        """``sum_i c_i v_i`` for pairs of a number, or a scalar tensor, and an
        array.  ``(-1.0, rho)`` in the place of a coefficient is their product:
        it tells the tape that two terms have the same scalar, whose gradient
        then needs one array for both."""
        out = None
        for c, v in terms:
            c = math.prod(c) if isinstance(c, tuple) else c
            v = v if isinstance(c, float) and c == 1.0 else c * v
            out = v if out is None else out + v
        return out

    def normal(self, v):
        """``A^H A v``."""
        return self._normal(v)

    def apply(self, op, v):
        """``op(v)`` for a linear operator."""
        return op(v)

    def pull(self, op, v):
        """``op.H(op(v))``, for a change of rho."""
        return op.N(v)

    def lift(self, op: Strained, x=None, field=None):
        """``(grad x + v, E v)`` of an image and a field, or of one of them."""
        return op.full(x, field)

    def drop(self, op: Strained, w, field: bool = False):
        """The adjoint of ``lift``, for the image or the ``field``."""
        return op.pull(w) if field else op.H(w)

    def sweep(self, op: Strained, r, back: bool):
        """See ``Strained.sweep``."""
        return op.sweep(r, back)

    def prox(self, prior, v, step, near=None):
        """The proximal step of ``prior``, whose result is ``near`` an image."""
        prox = getattr(prior, "prox", prior)
        # A state is never changed, and a proximal step may work in place, also where
        # its size is learned and the network does not depend on it.
        near = None if near is None else near.detach()
        with _native.starting(prior, near):
            return prox(v if recorded(v) or _reads(prior) else v.clone(), step)

    def split(self, prior, v, step, near=None):
        """The proximal step, and ``v`` less its result."""
        z = self.prox(prior, v, step, near)
        return z, v - z

    def solve(self, b, rho, linear: LinearSolve, start=None):
        """``x`` of ``(N + rho sum_j G_j^H G_j) x = b``.  The gradient is that
        of the solution, one more solve; none reaches ``start``."""
        how = {"iters": linear.iters, "tol": linear.tol, "check": 1}
        start = None if start is None else start.detach()
        return _penalised(
            self._normal, b, linear.G, rho, start, how, linear.precond
        )  # fmt: skip

    def resume(self, b, terms, rho, linear: LinearSolve, start, e):
        """``solve`` for ``b + sum_i c_i v_i``, given by the ``terms`` ``(c_i,
        v_i)``, where ``e = b - (N + rho sum_j G_j^H G_j) start`` is known: that
        saves an ``A^H A``.  Also returns ``e`` for the solution, without
        gradients.  ``rho`` has to be the same as before."""
        x = self.solve(self.sum((1.0, b), *terms), rho, linear, start)
        return x, self.left(b.detach(), x.detach(), rho, linear)

    @torch.no_grad()
    def left(self, b, x, rho, linear: LinearSolve):
        """``b - (N + rho sum_j G_j^H G_j) x``."""
        out = b - self._normal(x)
        for g in linear.G:
            out = out - rho * (x if g is None else g.N(x))
        return out.detach()

    def moved(self, change, whole) -> None:
        """Adds the norms of ``change``, terms as for ``sum``, and of the array
        ``whole`` to how far the step went, for who runs steps until they stop.
        Kept from ``Native`` alone, and where that was asked for."""

    def finish(self, made, reads=None):
        """The arrays of what a step made.  ``reads``: see ``Native.finish``."""
        return made


# --- the description ------------------------------------------------------------------


class Value:
    """An array of the step: what a tape's operations take and return."""

    __slots__ = ("shape", "tensor", "at", "__weakref__")

    def __init__(self, shape, tensor=None, at=-1) -> None:
        self.shape, self.tensor, self.at = tuple(shape), tensor, at


def _made_shape(op, shape):
    """The shape of what ``op`` makes of an array of ``shape``: a function keeps it,
    unless it is the adjoint of an object that says otherwise."""
    if isinstance(op, types.MethodType) and op.__name__ == "H":
        return getattr(op.__self__, "ishape", shape)
    return getattr(op, "oshape", shape)


class Native:
    """The operations of a step, collected and then run in C++."""

    #: Whether the image is a real one, two neighbours along its last axis an entry.
    pairs = False
    domain = None  # independent solver parts only, see Turn

    def _listed(self, shape):
        """Operators are bound to a part, but the list still describes the image."""
        if self.domain is None:
            return tuple(shape)
        local = self.domain.image
        if tuple(shape) == local:
            return self.domain.shape
        # The leading index of a gradient enumerates directions.
        if len(shape) == len(local) + 1 and tuple(shape[1:]) == local:
            return (shape[0], *self.domain.shape)
        raise OtherLayout

    def __init__(self, normal, like: torch.Tensor, plans: dict) -> None:
        self._normal, self.like, self.plans = normal, like, plans
        # Within a prior that a list calls those plans may be running.
        self.shared = None if _CALLING.get() else _shared(normal, like)
        #: Arrays nobody reads after this step, by identity: the list that reads
        #: one writes into it, and ``gone`` has it then.
        self.spent: set[int] = set()
        self.gone: set[int] = set()
        #: Whether what it returns goes to a next step alone, gradients alike.
        self.inner = False
        #: Arrays that are zero, by identity, as those of a start from zero.  Nothing
        #: is done to them: what a step makes of one is the array itself.
        self.zeros: set[int] = set()
        #: The squares of ``moved``, the change's and the whole's, added; None:
        #: nobody asks.
        self.far: list[float] | None = None
        self._begin()

    def _begin(self) -> None:
        self.step = _call.extension().Step()
        self.whats: list = []  # operators, layouts, linear systems, by number
        self.marks: dict = {}  # their numbers, by what tells them apart
        self.inputs: list[torch.Tensor] = []
        self.known: dict[int, int] = {}  # the inputs' numbers, by identity
        self.scalars: list = []
        self.pending: list[weakref.ref] = []

    def _what(self, what, mark, prior=None) -> int:
        """The number of an operator, a layout, or a linear system."""
        if mark not in self.marks:
            self.marks[mark] = len(self.whats)
            self.whats.append(what)
        return self.marks[mark]

    def _operator(self, op) -> int:
        if op is self._normal:
            return self._what(op, NORMAL)
        # A method is another object each time one asks for it.
        method = isinstance(op, types.MethodType)
        return self._what(op, op if method else id(op))

    def _add(self, kind, terms, shape, *, what=-1, t=ONE, part=0, dual=False) -> int:
        """One operation on numbered arrays: ``terms`` is what goes in, of each a
        coefficient, its scalar's number or -1, and the array."""
        return self.step.add(
            kind, tuple(terms), what, t, part, self._listed(shape), dual
        )

    def _in(self, v) -> int:
        """The number of an array, one of the caller's or one of the tape's."""
        t = v.tensor if isinstance(v, Value) else v
        if t is None:
            return v.at
        self._there(t)
        if id(t) not in self.known:
            self.known[id(t)] = self.step.array(self._listed(t.shape))
            self.inputs.append(t)
        return self.known[id(t)]

    def _there(self, t: torch.Tensor) -> None:
        if id(t) in self.gone:
            raise RuntimeError("a step read an array of the last one after its end")

    def _scalar(self, c):
        factor, c = c if isinstance(c, tuple) else (1.0, c)
        if isinstance(factor, Moving):  # the list has the factor
            factor, c = 1.0, factor * c
        if isinstance(c, torch.Tensor):
            for k, other in enumerate(self.scalars):
                if other is c:
                    return factor, k
        self.scalars.append(c)
        return factor, len(self.scalars) - 1

    def _made(self, at: int, shape) -> Value:
        v = Value(shape, at=at)
        self.pending.append(weakref.ref(v))
        return v

    def _none(self, v, *scalars) -> bool:
        """Whether ``v`` is zero, so that nothing is made of it.  The ``scalars`` that
        it would be multiplied by have their gradient still, which is zero."""
        if id(v) not in self.zeros:
            return False
        for c in scalars:
            number = c[1] if isinstance(c, tuple) else c
            if isinstance(number, torch.Tensor) and number.requires_grad:
                self._scalar(c)
        return True

    # --- operations, as in ``Plain`` ----------------------------------------------

    def sum(self, *terms):
        if self.zeros:
            left = [(c, v) for c, v in terms if not self._none(v, c)]
            if not left:
                return terms[0][1]
            terms = left
        # A fixed zero, as of the last iterate without over-relaxation: not read, so
        # its array is free earlier.
        zero = [fixed(c) and c == 0.0 for c, _ in terms]
        if not all(zero):
            terms = [term for term, none in zip(terms, zero, strict=True) if not none]
        # A one and minus one belong to the list, which may have a pass for them
        # (``Thin`` in runtime/common/list.h).
        unit = [fixed(c) and abs(c) == 1.0 for c, _ in terms]
        source = [
            (*((c, -1) if one else self._scalar(c)), self._in(v))
            for (c, v), one in zip(terms, unit, strict=True)
        ]
        shape = terms[0][1].shape
        return self._made(self._add(SUM, source, shape), shape)

    def normal(self, v):
        return self._apply(self._normal, v)

    def apply(self, op, v):
        return self._apply(op, v)

    def _apart(self, op, shape) -> bool:
        """Whether PyTorch has to run ``op``: a gradient reaches what it is
        made of, or may, in a function; or the array has axes ahead of the
        operator's own, over which that goes one by one."""
        known = isinstance(op, LinearOperator)
        if known and op.ishape != tuple(shape):
            return True
        return torch.is_grad_enabled() and (not known or live(op))

    def _apply(self, op, v):
        if op is self._normal and isinstance(op, LinearOperator) and self._none(v):
            return v
        if self._apart(op, v.shape):
            return op(self.materialize(v))
        if type(op) is Gradient and op._native:  # in one pass, where it can
            made = self._near(LIFT, op, op.oshape, [v], IMAGE)
            if made is not None:
                return made
        shape, source = _made_shape(op, v.shape), [(*ONE, self._in(v))]
        return self._made(self._add(RUN, source, shape, what=self._operator(op)), shape)

    def _near(self, kind, op: Strained | Gradient, shape, given, part):
        """A pass over neighbours; None where the passes do not know its axes."""
        if _native.grid(op.ishape, op) is None:
            return None
        source = [(*ONE, self._in(v)) for v in given]
        out = self._add(kind, source, shape, what=self._operator(op), part=int(part))
        return self._made(out, shape)

    def pull(self, op, v):
        """``op.N`` of ``v``, for a change of rho."""
        return self._apply(op.N, v)

    def lift(self, op: Strained, x=None, field=None):
        given = [v for v in (x, field) if v is not None]
        part = IMAGE * (x is not None) + FIELD * (field is not None)
        made = self._near(LIFT, op, op.oshape, given, part)
        if made is None:
            x, field = (v if v is None else self.materialize(v) for v in (x, field))
            return op.full(x, field)
        return made

    def drop(self, op: Strained, w, field: bool = False):
        shape = (len(op.axes), *op.ishape) if field else op.ishape
        made = self._near(DROP, op, shape, [w], field)
        return (
            Plain.drop(self, op, self.materialize(w), field) if made is None else made
        )

    def sweep(self, op: Strained, r, back: bool):
        made = self._near(SWEEP, op, r.shape, [r], back)
        return op.sweep(self.materialize(r), back) if made is None else made

    def prox(self, prior, v, step, near=None):
        return self._prox(prior, v, step, False, near)[0]

    def split(self, prior, v, step, near=None):
        return self._prox(prior, v, step, True, near)

    def _prox(self, prior, v, step, dual: bool, near=None):
        from . import priors as P

        shape = v.shape
        weight = getattr(prior, "weight", 0.0)
        if type(prior) in P.THROUGH_ZERO and self._none(v, weight * step):
            if prior._draws():  # the next step has the shift that it would have had
                _native.ProxStep(prior, shape, _native.Pool([self.like]), 1, False, 0)
            return v, v if dual else None
        if type(prior) is P.Average:  # its steps, each with the gradient by its weight
            z = prior.mean(lambda p, t: self._prox(p, v, t, False)[0], step, self.sum)
            return z, self.sum((1.0, v), (-1.0, z)) if dual else None
        if type(prior) in (P.L1, P.TotalVariation):
            prior = prior._on_device(self.like.device)
        known = compiled(prior, shape, self.pairs)
        if known is None and (what := self._stepped(prior, shape)) is not None:
            t = self._scalar(self.whats[what].strength() * step)
            source = [(*ONE, self._in(v))]
            z = self._made(self._add(STEP, source, shape, what=what, t=t), shape)
            return z, self.sum((1.0, v), (-1.0, z)) if dual else None
        if known is None:
            return self._called(prior, v, step, dual, near)
        kind, layout = known
        if kind == SUM:  # z = v / (1 + t)
            t = prior.weight * step
            u = self.sum((t / (1.0 + t), v)) if dual else None
            return self.sum((1.0 / (1.0 + t), v)), u
        source = [(*ONE, self._in(v))]
        if kind == CLAMP:
            what = self._what(None, CLAMP, prior)
            z = self._made(self._add(CLAMP, source, shape, what=what), shape)
            return z, self.sum((1.0, v), (-1.0, z)) if dual else None
        t = (layout if isinstance(layout, Slanted) else prior).weight * step
        t = self._scalar(t * prior.alpha[0] if isinstance(layout, Halves) else t)
        what = self._what(layout, bytes(layout), prior)
        z = self._add(SHRINK, source, shape, what=what, t=t, dual=dual)
        return self._made(z, shape), self._made(z + 1, shape) if dual else None

    def _called(self, prior, v, step, dual: bool, near):
        """A proximal step that is not C++: the list ends here, and PyTorch records
        what the prior does."""
        w = self.materialize(v)
        near = None if near is None else self.materialize(near)
        with unseen(self.inner):
            z = Plain.prox(self, prior, w, step, near)
        return z, self.sum((1.0, w), (-1.0, z)) if dual else None

    def _stepped(self, prior, shape) -> int | None:
        """The number of a ``Stepped``, or None where PyTorch runs the step.  Every
        application has its own, with shifts that its gradient needs again."""
        if (facts := _facts(prior, shape)) is None:
            return None
        mark = STEP, id(prior), tuple(shape), facts, len(self.whats)
        what = Stepped(prior, shape)
        if torch.is_grad_enabled() and what.behind(self.like.device) is None:
            return None
        if not what.made(_native.Pool([self.like]), 0).native:
            return None
        return self._what(what, mark, prior)

    def solve(self, b, rho, linear: LinearSolve, start=None):
        ops = self._normal, *linear.operators
        if any(self._apart(op, b.shape) for op in ops):
            b = self._early(b)
            start = None if start is None else self._early(start)
            return Plain(self._normal).solve(b, rho, linear, start)
        source, what = [(*ONE, self._in(b))], self._what(linear, linear.key())
        out = self._add(SOLVE, source, b.shape, what=what, t=self._scalar(rho))
        if start is not None:
            self.step.start(self._in(start))
        return self._made(out, b.shape)

    def resume(self, b, terms, rho, linear: LinearSolve, start, e):
        ops = self._normal, *linear.operators
        if any(self._apart(op, b.shape) for op in ops):
            terms = [(c, self._early(v)) for c, v in terms]
            start = self._early(start)
            return Plain(self._normal).resume(b, terms, rho, linear, start, e)
        if isinstance(e, torch.Tensor) and e.requires_grad:
            # The same tensor where this step has its memory: ``alone`` counts others.
            e = e.detach_() if id(e) in self.spent and not e._is_view() else e.detach()
        at = self._in(b)
        x = self.solve(self.sum((1.0, e), *terms), rho, linear, start)
        left = self._made(self.step.resume(self._in(e), at), b.shape)
        return x, self.sum((1.0, left), *((_less(c), v) for c, v in terms))

    # --- running --------------------------------------------------------------------

    def moved(self, change, whole) -> None:
        if self.far is None or torch.is_grad_enabled():
            return
        for i, v in enumerate((self.sum(*change), whole)):
            self.step.measure(self._in(v), i)

    def finish(self, made, reads=None):
        """The arrays of what a step made, in dictionaries, tuples, or alone. ``reads``:
        the entries of the dictionary whose values somebody reads, if not all.  Of the
        others there is a tensor for the graph, without memory."""
        some = None
        if reads is not None:
            some = {v.at for v in _values([made[name] for name in reads])}
        self._run([v for v in _values(made) if v.tensor is None], some)
        return _arrays(made)

    def materialize(self, v) -> torch.Tensor:
        """One array now.  Others that the step still refers to are made too."""
        if isinstance(v, torch.Tensor):
            self._there(v)
            return v
        if v.tensor is None:
            self._run([w for r in self.pending if (w := r()) is not None])
        return v.tensor

    def _early(self, v) -> torch.Tensor:
        """``materialize`` in the middle of a step that goes on to read its arrays: the
        list so far may not write into those of the step before."""
        spent, self.spent = self.spent, set()
        try:
            return self.materialize(v)
        finally:
            self.spent = spent

    def _plan(self, outputs, shapes, learned) -> Plan:
        """The plan of what was described: one there is, or a new one."""
        constant = self.known.get(id(self.like), -1)
        normal, plans = self._normal, self.plans
        if self.shared is not None and all(_lasting(w, normal) for w in self.whats):
            normal, plans = self.shared
        # The gradient of a whole solve reads what this one step keeps in every turn.
        results = _stream._ONE_STEP.get() and _native.halves()
        key = (
            (id(normal), self.like.dtype, self.like.device, _stream._SETTINGS.get()),
            _places._asked(),
            (constant, self.pairs, results, self.domain),
            self.step.key(),
            tuple(self.marks),
            tuple(outputs),
            tuple(learned),
        )
        plan = plans.get(key)
        if plan is None:
            whats = [normal if w is self._normal else w for w in self.whats]
            how = (
                tuple(outputs),
                tuple(learned),
                constant,
                self.like,
                self.pairs,
                results,
            )
            plan = Plan(normal, self.step, whats, shapes, *how, domain=self.domain)
            while len(plans) >= PLANS:
                plans.pop(next(iter(plans)))
            plans[key] = plan
        return plan

    def _run(self, wanted: list[Value], reads: set[int] | None = None) -> None:
        if not wanted:
            return
        unique = {v.at: v for v in wanted}
        learned = [
            isinstance(s, torch.Tensor) and s.requires_grad for s in self.scalars
        ]
        if not torch.is_grad_enabled():
            learned = [False] * len(learned)
        given = None
        if any(learned):
            pairs = zip(self.scalars, learned, strict=True)
            given = _stacked([s for s, on in pairs if on])
        values = _numbers(self.scalars, learned, given)
        plan = self._plan(unique, [v.shape for v in unique.values()], learned)
        needs = tuple(torch.is_grad_enabled() and t.requires_grad for t in self.inputs)
        spent = tuple(id(t) in self.spent and alone(t) for t in self.inputs)
        self.gone |= {id(t) for t, on in zip(self.inputs, spent, strict=True) if on}
        if any(needs) or given is not None:
            some = tuple(reads is None or at in reads for at in unique)
            how = plan, needs, spent, self.inner, values, some
            made = _Step.apply(*how, given, *self.inputs)
        else:
            made, _, numbers = plan.forward(None, values, self.inputs, spent)
            for i, number in enumerate(numbers):
                self.far[i] += number
        found = dict(zip(unique, made, strict=True))
        for v in wanted:
            v.tensor = found[v.at]
        self._begin()


class Interrupted(Exception):
    """A step that PyTorch has to run a part of."""


class OtherLayout(Exception):
    """The solver needs a list built directly on the part."""


class Turn(Native):
    """Collects one step of many that run one after another in C++: the arrays that
    a step hands to the next are ``Value``s here."""

    def __init__(
        self, normal, like: torch.Tensor, plans: dict, shapes, domain=None
    ) -> None:
        super().__init__(normal, like, plans)
        self.domain = domain
        arrays = [self.step.array(self._listed(s)) for s in shapes]
        self.state = [Value(s, at=k) for s, k in zip(shapes, arrays, strict=True)]
        self.first = len(arrays)
        #: The priors that Python runs, by the number of their steps.
        self.priors: dict[int, object] = {}

    def _called(self, prior, v, step, dual: bool, near):
        # One run of the list calls it: no gradient is wanted here.
        shape = tuple(v.shape)
        what = self._what(Called(shape), (STEP, "called", shape, len(self.whats)))
        self.priors[what] = prior
        source = [(*ONE, self._in(v))]
        at = self._add(STEP, source, shape, what=what, t=self._scalar(step))
        if near is not None:
            self.step.start(self._in(near))
        z = self._made(at, shape)
        return z, self.sum((1.0, v), (-1.0, z)) if dual else None

    #: Whether what is there for a change of rho waits for one, see ``_splits.admm``.
    waits = False

    def pull(self, op, v):
        if type(op) is Gradient and _native.grid(op.ishape, op) is not None:
            both = op, op.H  # one pass, see ``Thin::curve`` in runtime/common/list.h
        else:
            both = (op.N,)
        for part in both:
            v = self._apply(part, v)
            if self.waits:
                self.step.when(MOVED, -1)
        return v

    def square(self, terms, k: int) -> None:
        """The number ``k`` that the step measures is the square of this sum's norm."""
        self.step.square(tuple((*c, self._in(v)) for c, v in terms), k, 0)

    def _run(self, wanted) -> None:
        raise Interrupted

    def materialize(self, v):
        raise Interrupted

    def described(self, made) -> tuple:
        """The plan of the step that ends with the arrays ``made``, and the values of
        its scalars."""
        outputs = [v.at if isinstance(v, Value) else self._in(v) for v in made]
        plan = self._plan(outputs, [v.shape for v in made], [False] * len(self.scalars))
        return plan, _numbers(self.scalars)


class Joined(Native):
    """Collects all steps of a run as one list, and one node of PyTorch's graph."""

    def _called(self, prior, v, step, dual: bool, near):
        raise Interrupted

    def materialize(self, v):
        raise Interrupted


def _shared(normal, like):
    """A handle on ``normal`` and the plans it keeps from one run to the next, for
    small images: made again, they took 3 ms of a backward pass of 25 ms (96^3, A40).
    None for large ones, whose plans depend on the memory that is free."""
    if normal is None:
        return None, ALONE
    small = like.numel() <= SMALL and isinstance(normal, LinearOperator)
    if not small or live(normal):
        return None
    kept = normal._kept
    if "tape" not in kept:
        kept["tape"] = bare(normal), {}
    return kept["tape"]


def _at_a_point(prior) -> bool:
    """Whether a prior is a derivative at an image, or made of such: it holds that
    image, and no later solve has the same."""
    from . import priors as P

    inside = [getattr(prior, "prior", None), *getattr(prior, "priors", ())]
    inside += [p for _, p in getattr(prior, "parts", ())]
    return type(prior) in (P.Slope, P.Tangent) or any(
        _at_a_point(p) for p in inside if p is not None
    )


def _lasting(what, normal) -> bool:
    """Whether what an operation refers to may be kept with ``normal``: that itself,
    or something small that the prior keeps."""
    if isinstance(what, LinearSolve):
        # ``few`` holds the maps of a solve and its arrays (``_places.Places``).
        return (
            what.precond is None
            and not what.few
            and all(
                g is None or type(g) in (Gradient, Strained, Pair) for g in what.given
            )
        )
    if isinstance(what, Stepped):
        return not _at_a_point(what.prior)
    if isinstance(what, _native.Layout) and what.where:
        return False  # factors for every voxel
    small = Halves | _native.Layout | Called
    if what is normal or what is None or isinstance(what, small):
        return True
    return type(getattr(what, "op", what)) in (Gradient, Strained, _Symbol)


# Functions of the module: one inside another that calls itself is a cycle, and
# would keep the arrays of a step until Python's garbage collector runs.
def _values(v):
    """The ``Value``s in dictionaries, lists and tuples."""
    if isinstance(v, dict | list | tuple):
        for w in v.values() if isinstance(v, dict) else v:
            yield from _values(w)
    elif isinstance(v, Value):
        yield v


def _arrays(v):
    """The same with their arrays instead."""
    if isinstance(v, dict):
        return {k: _arrays(w) for k, w in v.items()}
    if isinstance(v, list | tuple):
        return tuple(_arrays(w) for w in v)
    return v.tensor if isinstance(v, Value) else v


def _less(c):
    """``-c`` for a coefficient of ``sum``, without its gradient."""
    factor, c = c if isinstance(c, tuple) else (1.0, c)
    return -factor * (c.detach() if isinstance(c, torch.Tensor) else c)


def _plain(t: torch.Tensor) -> torch.Tensor:
    """The entries of ``t`` one after another, without its history: another
    object, as a result may be made in its memory (``Native.gone``)."""
    t = t.detach()
    t = t.resolve_conj() if t.is_conj() else t
    return t if t.is_contiguous() else t.contiguous()


def _stacked(scalars) -> torch.Tensor:
    """Scalar tensors as one, on their device if they share it."""
    devices = {s.device for s in scalars}
    device = devices.pop() if len(devices) == 1 else torch.device("cpu")
    return torch.stack([s.reshape(()).double().to(device) for s in scalars])


def _numbers(scalars, learned=(), given=None) -> tuple[float, ...]:
    """The values of numbers and scalar tensors: one transfer for all.  Those that are
    ``learned`` may be together in ``given`` already."""
    asked = [s for s in scalars if isinstance(s, torch.Tensor)]
    if given is None or len(asked) > sum(learned):
        given = _stacked([s.detach() for s in asked]) if asked else None
    read = iter(() if given is None else given.tolist())
    return tuple(
        next(read) if isinstance(s, torch.Tensor) else float(s) for s in scalars
    )


# --- to look at -----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Operation:
    """One operation of a step.  Arrays are named as the state names them,
    ``"x"`` or ``"z[0]"``; what the step hands on has a prime, and what only
    lives inside it is ``"%1"``, ``"%2"``, ..."""

    kind: str  # "operator", "combine", "prox" or "solve"; of a field's prior
    # "lift", "drop" and "sweep" too, see ``Plain``
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    #: Of the arrays read: a proximal step and a solve combine theirs first.  A
    #: solve reads its start last, which has none.
    coefficients: tuple[float, ...]
    what: object  # the operator, the prior or the ``LinearSolve``
    native: bool  # runs in C++
    shapes: tuple[tuple[int, ...], ...]  # of the arrays written

    def __str__(self) -> str:
        known = dict(enumerate(self.coefficients))
        terms = [
            r if known.get(i, 1.0) == 1.0 else f"{known[i]:g} {r}"
            for i, r in enumerate(self.reads)
        ]
        what = "" if self.what is None else f" {self.what!r}"
        where = "" if self.native else " in PyTorch"
        out = f"{', '.join(self.writes)} = {self.kind}{what}"
        return f"{out}({', '.join(terms)}){where}"


class Listing(Native):
    """Collects the operations and runs none."""

    def __init__(self, normal, like: torch.Tensor) -> None:
        super().__init__(normal, like, {})

    def _apart(self, op, shape) -> bool:
        return False

    def _what(self, what, mark, prior=None) -> int:
        return super()._what(prior or what, id(prior or what))

    def _prox(self, prior, v, step, dual: bool, near=None):
        if compiled(prior, v.shape) is not None:
            return super()._prox(prior, v, step, dual, near)
        what = self._what(prior, id(prior))
        z = self._add(PROX, [(*ONE, self._in(v))], v.shape, what=what)
        z = self._made(z, v.shape)
        return z, self.sum((1.0, v), (-1.0, z)) if dual else None

    def operations(self, state, made: dict) -> list[Operation]:
        names: dict[int, str] = {}

        def name(at, value, prime="") -> None:
            if isinstance(value, tuple):
                for i, v in enumerate(value):
                    name(f"{at}[{i}]", v, prime)
            elif isinstance(value, Value):
                names[value.at] = at + prime
            elif id(value) in self.known:
                names.setdefault(self.known[id(value)], at)

        for f in dataclasses.fields(state):
            name(f.name, getattr(state, f.name))
        for at, value in made.items():
            name(at, value, "'")
        keep = tuple(v for v, n in names.items() if n.endswith("'"))
        out, inner = [], 0
        kinds = {RUN: "operator", SUM: "combine", SOLVE: "solve"}
        kinds |= {LIFT: "lift", DROP: "drop", SWEEP: "sweep"}
        passes = self.step.passes(keep, _numbers(self.scalars))
        for kind, what, reads, coefficients, writes, shapes in passes:
            for v in (*reads, *writes):
                if v not in names:
                    inner += 1
                    names[v] = f"%{inner}"
            what = None if what < 0 else self.whats[what]
            alive = isinstance(what, LinearOperator) and live(what)
            made_by = Operation(
                kinds.get(kind, "prox"),
                tuple(names[v] for v in reads),
                tuple(names[v] for v in writes),
                coefficients,
                what,
                kind != PROX and not alive,
                shapes,
            )
            out.append(made_by)
        return out


# --- a list and its transpose ---------------------------------------------------------


class _Step(Once):
    """A list as one node of PyTorch's graph."""

    @staticmethod
    def forward(ctx, plan, needs, spent, owned, values, reads, given, *inputs):
        ctx.set_materialize_grads(False)
        ctx.owned = owned
        ctx.plan, ctx.needs, ctx.values = plan, needs, values
        ctx.device = None if given is None else given.device
        ctx.drawn = {}  # the random shifts of its proximal steps
        how = spent, ctx.drawn, reads
        made, saved, _ = plan.forward(needs, values, inputs, *how)
        ctx.unread, ctx.rough = (), {}  # see ``last``
        others = [t for t, gone in zip(inputs, spent, strict=True) if not gone]
        sizes = [t.numel() * t.element_size() for t in saved]
        saved, ctx.shapes = _lighter(saved, [*made, *others], plan.halved)
        ctx.aside = list(map(_stream.aside, saved, sizes))
        ctx.early = None
        stay = zip(saved, ctx.aside, strict=True)
        # Another tensor of the same memory: a hook of ``saved_tensors_hooks`` may hold
        # what it gets as an object of Python, which ``alone`` could not count.
        ctx.save_for_backward(
            *(t.detach() if away is None else None for t, away in stay)
        )
        return tuple(made)

    @staticmethod
    # `block.native = False` records every operation
    def backward(ctx, *grads):
        given = tuple(g is not None for g in grads)
        unread, ctx.unread = ctx.unread, ()
        rough, ctx.rough = ctx.rough, {}
        some = tuple(n and i not in unread for i, n in enumerate(ctx.needs))
        if not any(given) or (unread and not any(some)):
            return (None,) * (7 + len(ctx.needs))
        # Gradients from the step after this one, which only this one reads.
        spent = tuple(ctx.owned and alone(g) for g in grads if g is not None)
        if len({id(g) for g in grads if g is not None}) < len(spent):
            spent = ()
        grads = [
            rough.get(i) or g.resolve_conj().contiguous()
            for i, g in enumerate(grads)
            if g is not None
        ]
        rough.clear()
        saved = _back(ctx)
        fresh = [
            away is not None or shape is not None
            for away, shape in zip(ctx.aside, ctx.shapes, strict=True)
        ]
        for f, _ in ctx.next_functions:
            _ahead(f)
        numbers, made = ctx.plan.backward(
            *(ctx.needs, some, given, ctx.values, saved, grads, spent, all(fresh)),
            drawn=ctx.drawn,
        )
        if ctx.device is not None:
            numbers = torch.tensor(numbers, dtype=torch.float64, device=ctx.device)
        else:
            numbers = None
        made = iter(made)
        made = [next(made) if n else None for n in some]
        return None, None, None, None, None, None, numbers, *made

    absent = True

    @staticmethod
    def jvp(ctx, _plan, _needs, _spent, _owned, _values, _reads, given, *moved):
        if given is not None and given.any():
            raise NotImplementedError("along what is learned")
        some = tuple(v is not None for v in moved)
        if not any(some):
            return (None,) * len(ctx.plan.shapes)
        spent = tuple(ctx.owned and v is not None and alone(v) for v in moved)
        moved = [v.resolve_conj().contiguous() for v in moved if v is not None]
        if len({id(v) for v in moved}) < len(moved):
            spent = (False,) * len(spent)
        spent = tuple(s for s, on in zip(spent, some, strict=True) if on)
        how = ctx.needs, some, ctx.values, _back(ctx), moved, spent
        return tuple(ctx.plan.tangent(*how, drawn=ctx.drawn))


def _back(node, again: bool = False) -> list[torch.Tensor]:
    """What a step kept, where it runs.  ``again``: the step is transposed once more
    after this, whatever PyTorch's own backward pass says."""
    early, node.early = node.early or {}, None
    saved = [
        (
            t
            if away is None
            else (
                early.pop(i).take()
                if i in early
                else _stream.fetched(away, node.plan.device)
            )
        )
        for i, (t, away) in enumerate(zip(node.saved_tensors, node.aside, strict=True))
    ]
    if not again and any(shape is not None for shape in node.shapes):
        node.maybe_clear_saved_tensors()  # unless the graph is used once more
    return [
        t if shape is None else _Packed(t, shape)
        for t, shape in zip(saved, node.shapes, strict=True)
    ]


class _Packed(NamedTuple):
    """An array in half precision (``_native.halve``)."""

    tensor: torch.Tensor
    shape: tuple[int, ...]


#: Bytes from which on an array waits for its gradient in half precision: there is one
#: of every step.  10 steps of 1024 x 1024: as fast as with whole ones.
_HALVED = 1 << 20


def _differs(what) -> bool:
    return type(what) in (Gradient, Strained, _Divergence) or (
        type(what) is _Adjoint and type(what.op) is Gradient
    )


def _halved(normal, whats) -> float:
    """From how many bytes on a step of ``whats`` keeps an array in halves.

    Later where coefficients are shrunk one by one, as those of wavelets: rounding
    takes the closest ones over the threshold, where the derivative jumps, and that
    is 2 to 5 % of a slice's gradient (0.5 % with finite differences)."""
    plain = _native.Layout, Halves, Slanted, LinearSolve
    others = [w for w in whats if w is not normal and not isinstance(w, plain)]
    small = others and all(map(_differs, others))
    return _HALVED if small else max(_HALVED, _stream._LARGE)


def _lighter(saved, others, least):
    """What a step keeps for its gradient, and the shape of what is in half precision
    of that, or None: large arrays that nobody else holds, as ``others`` are held.
    A gradient is no more exact than the image it is taken at."""
    held = {t.untyped_storage().data_ptr() for t in others}
    out, shapes = [], []
    for t in saved:
        light = t.numel() * t.element_size() >= least and _native.halves()
        light = light and t.dtype == torch.complex64
        light = light and t.untyped_storage().data_ptr() not in held
        out.append(_native.halve(t) if light else t)
        shapes.append(t.shape if light else None)
    return out, shapes


def _ahead(node) -> None:
    """Has what a step kept come back while the one after it is transposed."""
    if not isinstance(getattr(node, "plan", None), Plan) or node.early is not None:
        return
    node.early = {}
    for i, away in enumerate(node.aside):
        if away is not None:
            coming = _stream.Early.start(away, node.plan.device)
            if coming is None:
                return
            node.early[i] = coming


def _source(begin):
    """The node that the gradient edges ``begin`` leave."""
    return next(at.node for at in begin if at is not None)


def one_list(made, begin):
    """The node of the one list that made an array of ``begin`` ones, all these but
    for what has no gradient (None); ``made`` and ``begin`` are gradient edges.  None
    where there are several, or PyTorch ran a part."""
    nodes = {e.node for e in made if e is not None}
    node = nodes.pop() if len(nodes) == 1 else None
    if not isinstance(getattr(node, "plan", None), Plan):
        return None
    reads = {f for f, _ in node.next_functions[-len(node.needs) :]}
    return node if _source(begin) in reads else None


def last(made, begin, total) -> list:
    """Says that the step which made ``made`` of ``begin`` is transposed once more, for
    what it read beside them: nobody reads the gradients of ``begin`` then.  Returns the
    gradients ``total`` to go on with: what is in halves of them goes past PyTorch."""
    node, total = one_list(made, begin), list(total)
    if node is not None and node.device is None:  # nothing in it is learned
        first, inputs = _source(begin), node.next_functions[-len(node.needs) :]
        node.unread = tuple(i for i, (f, _) in enumerate(inputs) if f is first)
        for i, v in enumerate(total):
            if isinstance(v, _native.Rough):
                node.rough[made[i].output_nr] = v
                total[i] = v.tensor.new_zeros(()).expand(v.shape)
    return [v.wide() if isinstance(v, _native.Rough) else v for v in total]


def _iterating(made, begin, source, moving, own, mixed: bool, rough=False):
    """The list that transposes the step which made ``made`` of ``begin`` again and
    again (``Step::adjoint``), for its arrays ``moving``.  ``own``: for which of them a
    turn adds one from outside, or None where it adds up the terms.  ``rough``: duals
    that start as zero may be in half precision.  Returns the step's
    node, the list, what it reads of the step, and ``moving`` in the order of the step's
    inputs and of its outputs.  None where the step is not one list."""
    node = one_list(made, begin)
    if node is None or not moving or any(made[i] is None for i in moving):
        return None
    first, plan = _source(begin), node.plan
    # By input of the list: which of ``begin`` it is.
    inputs = [
        at if f is first and at in moving else None
        for f, at in node.next_functions[-len(node.needs) :]
    ]
    order = [i for i in inputs if i is not None]
    if sorted(order) != moving:
        return None
    for (f, _), i in zip(node.next_functions[-len(node.needs) :], inputs, strict=True):
        # What else has a gradient is learned or the data's, given as ``source``: not
        # what a network made of the arrays on the way.
        if i is None and f not in (None, first, source) and not hasattr(f, "variable"):
            return None
    after = tuple(made[i].output_nr for i in order)
    if len(set(after)) != len(after):
        return None
    some = tuple(i is not None for i in inputs)
    added = () if own is None else tuple(i in own for i in order)
    how = node.needs, some, after, added, mixed, rough
    if how not in plan._repeated:
        try:
            run, wants = plan.step.adjoint(*how)
        except RuntimeError:  # a gradient that is zero, or a plain copy
            return None
        plan._repeated[how] = Compiled(plan, run), wants
    run, wants = plan._repeated[how]
    saved = _back(node, again=True)  # for what the step made of the data
    sorts = sorted(moving, key=lambda i: made[i].output_nr)
    return node, run, [saved[k] for k in wants], order, sorts


#: With a tolerance from here on, how far an array moved is known well enough from the
#: array before and after (single precision).
_ROUNDING = 1e-5


def settled(made, begin, source, grads, iters: int, tol: float):
    """``v = g + J^T v``, ``iters`` times from ``v = g`` or until it moves by less than
    ``tol`` of its norm, for the gradients ``g`` in ``grads``, None where there is none,
    and how many times that was: what ``iterated`` makes of them with as many terms, but
    this holds ``v`` alone, not the last term beside the sum.  None where the step
    is not one list or memory is short, for a tolerance near the rounding of ``v`` and
    for a linear solve in the step, which needs fewer digits of a term than of ``v``.
    """
    if 0 < tol < _ROUNDING:
        return None
    node = one_list(made, begin)
    if node is None:
        return None
    # An array that the step makes and does not read has no gradient there.
    into, first = node.next_functions[-len(node.needs) :], _source(begin)
    moving = sorted(at for f, at in into if f is first and made[at] is not None)
    own = [i for i, g in enumerate(grads) if g is not None]
    if not own or not set(own) <= set(moving):
        return None
    like = node.plan.like
    shapes = {i: node.plan.shapes[made[i].output_nr] for i in moving}
    zero = [math.prod(shapes[i]) for i in moving if i not in own]  # at the start
    rough = not tol and iters <= _native.ROUGH and _native.halves()
    rough = rough and like.dtype == torch.complex64
    rough = rough and max(zero, default=0) * like.element_size() >= _HALVED
    found = _iterating(made, begin, source, moving, own, tol > 0, rough)
    if found is None or any(isinstance(w, LinearSolve) for w in found[0].plan.whats):
        return None
    _, run, inputs, order, sorts = found
    at = len(inputs)
    state = [at + sorts.index(i) for i in order]
    for k, i in enumerate(sorts, at):
        shape = run.cells[run.inputs[k]]
        if k in run.halves:  # its own shape, for what comes back
            inputs.append(torch.empty(shapes[i], dtype=like.dtype, device="meta"))
        else:
            inputs.append(grads[i].clone() if i in own else run.like.new_zeros(shape))
    inputs += [grads[i] for i in order if i in own]
    how = {"drawn": node.drawn, "wide": True}
    found = run.repeat(inputs, state, [node.values], iters, tol, **how)
    if found is None:
        return None
    total = [None] * len(grads)
    for i, v in zip(order, found[0], strict=True):
        total[i] = v
    return total, found[1]


def iterated(made, begin, source, term, total, iters: int, tol: float, mixing=None):
    """The sum ``total`` with ``J^T d`` of a step, ``J^T J^T d``, ... added, for its
    last ``term`` ``d``, until one is less than ``tol`` of it, and how many that were:
    in C++.  The step made ``made`` of ``begin``: gradient edges, so that the arrays
    need not live, and None for an array without a gradient.  ``term`` is None for one
    that takes no part.  The arrays are written into.  None where the step is not one
    list, or memory is short: then they are not.

    ``mixing(arrays)`` is what mixes the terms' sum ``v = d + J^T v`` instead."""
    moving = [i for i, d in enumerate(term) if d is not None]
    own, mixed = (None, False) if mixing is None else (moving, True)
    found = _iterating(made, begin, source, moving, own, mixed)
    if found is None:
        return None
    node, run, inputs, order, sorts = found
    if mixing is not None:
        first = len(inputs)
        state = [first + sorts.index(i) for i in order]
        inputs += [term[i].clone() for i in sorts] + [term[i] for i in order]
        mixed = mixing([term[i] for i in order])
        how = {"mixing": mixed, "drawn": node.drawn}
        found = run.repeat(inputs, state, [node.values], iters, tol, **how)
        if found is None:
            return None
        total = list(total)
        for i, v in zip(order, found[0], strict=True):  # d is in both
            total[i] = v.add_(total[i]).sub_(term[i])
        return total, found[1]
    inputs += [term[i] for i in sorts]
    inputs += [total[i] for i in order]
    state = range(len(inputs) - len(order), len(inputs))
    others = [t for i, t in enumerate(total) if t is not None and i not in moving]
    beside = sum(norm(t) ** 2 for t in others)
    how = beside, None, node.drawn
    found = run.repeat(inputs, state, [node.values], iters, tol, *how)
    if found is None:
        return None
    total = list(total)
    for i, h in zip(order, found[0], strict=True):
        total[i] = h
    return total, found[1]


def _on_card(device) -> bool:
    """Whether a list runs where every pass reads its arrays from memory again."""
    return device.type != "cpu"


class Plan:
    """A step's list in C++ and its transposes: ``whats`` are the operators,
    layouts and systems by number, ``outputs`` the arrays it returns, of ``shapes``."""

    def __init__(
        self,
        normal,
        step,
        whats,
        shapes,
        outputs,
        learned,
        constant,
        like,
        pairs=False,
        results=False,
        domain=None,
    ) -> None:
        self.pairs = pairs  # see ``Native.pairs``
        self.normal, self.step, self.whats = normal, step, list(whats)
        self.dtype, self.device = like.dtype, like.device
        self.like = like.new_empty(()).expand(like.shape)
        self.few = None
        self.halved = _halved(normal, whats)
        self.shapes = shapes
        self._grids = [self._describe(i, w) for i, w in enumerate(whats)]
        if results:  # see ``Step::result`` (runtime/common/list.h)
            step.results()
        if domain is not None:
            domain.dependencies(step, len(self.whats))
        inputs = step.finish(outputs, learned, constant, _on_card(self.device))
        self.placed = None
        if domain is not None:
            self.placed = domain.apply(step, local=True)
            if self.placed is None:
                raise OtherLayout
        self.none = (False,) * len(inputs)
        self._forward: dict = {}
        self._backward: dict = {}
        self._tangent: dict = {}
        self._repeated: dict = {}

    def _describe(self, at: int, what):
        """The facts the list needs of an operator, a layout or a linear system.
        Returns what has to live as long as this."""
        if isinstance(what, LinearSolve):
            terms = tuple(range(len(self.whats), len(self.whats) + len(what.terms)))
            self.whats += what.terms
            if what.few is not None:
                self.few = what.few or None
            elif what.precond is None:
                # Every place along the readout is a problem of its own there
                # (runtime/parts.h), whatever comes before and after.
                like, iters = self.like, what.iters
                self.few = _places.within(self.normal, what.G, like, self.device, iters)
            how = what.tol, what.drop, what.iters, self.few is not None
            self.step.system(at, what.identities, terms, *how)
            real = None if what.identities else real_images(self.normal)
            if real is not None:
                self.step.real(at, len(self.whats))
                self.whats.append(real)
        elif isinstance(what, Halves):
            first, second = map(ctypes.addressof, (what.first, what.second))
            rest = what.split, what.ratio, None, None, 0.0, 0.0
            self.step.shrinkage(at, first, second, *rest)
        elif isinstance(what, Slanted):
            second = None if what.second is None else ctypes.addressof(what.second)
            points = (*(p.data_ptr() for p in what.points), None)[:2]
            units = (*what.units, 0.0)[:2]
            rest = second, what.split, what.ratio, *points, *units
            self.step.shrinkage(at, ctypes.addressof(what.first), *rest)
        elif isinstance(what, _native.Layout):
            self.step.shrinkage(
                at, ctypes.addressof(what), None, 0, 0.0, *(None, None, 0.0, 0.0)
            )
        elif isinstance(what, Stepped):
            self.step.proximal(at, what.room, what.behind(self.device) or ())
        elif _differs(what):
            back = type(what) in (_Divergence, _Adjoint)
            what = what.H if back else what
            grid = _native.grid(what.ishape, what, pairs=self.pairs)
            if grid is not None:
                shapes = tuple(what.ishape), tuple(what.oshape), len(what.axes)
                how = type(what) is Gradient, back
                self.step.near(at, *shapes, *how, ctypes.addressof(grid))
            return grid
        return None

    def forward(self, needs, values, inputs, spent=(), drawn=None, reads=None):
        """The outputs, the arrays the transpose reads for the inputs that ``needs``
        a gradient, none without, and the numbers that were to be measured.  Inputs
        that are ``spent`` lose their values.  ``drawn`` gets the random shifts.
        ``reads``: of each output whether somebody does; the others are not made."""
        saved = () if needs is None else self.step.saved(needs)
        spent = spent if any(spent) else self.none
        reads = (True,) * len(self.shapes) if reads is None else reads
        key = saved, spent, reads
        if key not in self._forward:
            self._forward[key] = Compiled(self, self.step.forward(needs, spent, reads))
        run = self._forward[key]
        made = iter(run.run(values, inputs, drawn))
        some = zip(self.shapes, reads, strict=True)
        some = [
            next(made) if on else self.like.new_empty(()).expand(s) for s, on in some
        ]
        return some, list(made), run.list.gradients()

    def repeat(
        self,
        state,
        constants,
        values,
        count: int,
        still=0.0,
        mixed=None,
        rough=False,
        priors=(),
        image=False,
    ):
        """The arrays ``state`` after ``count`` steps, each from what the last one
        made, and how many it took until they moved by less than ``still`` of their
        norm.  Their memory is used.  ``values`` are the scalars of every step, the
        last ones for all that follow.  ``mixed``: a ``_native.Mixing``, and which of
        the arrays it is for.  None where the memory is short.  ``rough``: see
        ``roughly``.  ``priors``: of every step, like ``values``, those that Python
        runs, by the number of their ``Called``.  ``image``: only the first of the
        arrays is wanted."""
        mixing, which = mixed or (None, ())
        run = self._again(len(state), still > 0, which, rough, image)
        inputs, some = (*state, *constants), range(len(state))
        how = {"mixing": mixing, "priors": priors}
        return run.repeat(inputs, some, values, count, still, **how)

    def _again(
        self, state: int, tested: bool, which=(), rough: bool = False, image=False
    ):
        key = which or tested, rough, image
        if key not in self._repeated:
            how = tested, which, rough, image
            made = self.step.repeated(tuple(range(state)), *how)
            self._repeated[key] = Compiled(self, made)
        return self._repeated[key]

    def roughly(self, state: int, count: int) -> bool:
        """Whether ``count`` steps from the start, of which only the image is wanted,
        hold the arrays of finite differences in half precision, as ``mr.admm`` does."""
        if count > _native.ROUGH or self.like.dtype != torch.complex64:
            return False
        return _native.halves() and bool(
            self._again(state, False, (), True, True).halves
        )

    def backward(
        self,
        needs,
        some,
        given,
        values,
        saved,
        grads,
        spent=(),
        fresh=False,
        drawn=None,
    ):
        """The gradients of the learned scalars and of ``some`` inputs, all that
        ``needs`` one, or without the scalars' fewer.  ``fresh``: ``saved`` are copies
        that nobody else reads."""
        packed = tuple(isinstance(t, _Packed) for t in saved)
        rough = tuple(isinstance(g, _native.Rough) for g in grads)
        key = needs, some, given, spent if any(spent) else (), fresh, packed, rough
        if key not in self._backward:
            made, *where = self.step.backward(*key)
            self._backward[key] = Compiled(self, made), *where
        run, wants, places = self._backward[key]
        for i, g in enumerate(grads):
            if rough[i] and len(wants) + i in run.halves:
                run.list.scaled(g.unit)
                grads[i] = g.tensor
            elif rough[i]:
                grads[i] = g.wide()
        inputs = [*(saved[i] for i in wants), *grads]
        saved.clear()  # what is unpacked goes
        made = run.run(values, inputs, drawn)
        return run.list.gradients(), [None if i < 0 else made[i] for i in places]

    def tangent(self, needs, some, values, saved, moved, spent=(), drawn=None):
        """The changes of the outputs for those of ``some`` inputs, None where there
        are none."""
        key = needs, some, spent
        if key not in self._tangent:
            made, *where = self.step.tangent(*key)
            self._tangent[key] = Compiled(self, made, ahead=True), *where
        run, wants, places = self._tangent[key]
        made = run.run(values, [*(saved[i] for i in wants), *moved], drawn)
        return [None if i < 0 else made[i] for i in places]


class _Cells(_native.Pool):
    """The arrays of a list, which have memory only while it runs."""

    def __init__(self, shapes, dtype, device, over=()) -> None:
        super().__init__(
            [torch.empty(s, dtype=dtype, device="meta") for s in shapes], device
        )
        # A prior can borrow one or both solve vectors. Several priors
        # can use the same group at different times. Validate the groups
        # once, before a list can install pointers to any of their views.
        self._blocks = {}
        self._shared = set()
        for k, first, count in over:
            if (
                count not in (1, 2)
                or not 0 <= k < len(self.buffers)
                or not 0 <= first <= len(self.buffers) - count
                or k in self._shared
            ):
                raise ValueError("invalid solver overlay")
            self._shared.add(k)
            if first not in self._blocks:
                group = range(first, first + count)
                if any(
                    i in self._shared
                    or self.buffers[i].shape != self.buffers[first].shape
                    for i in group
                ):
                    raise ValueError("overlapping or mismatched solver overlay")
                self._shared.update(group)
                self._blocks[first] = (count, [])
            length, borrowers = self._blocks[first]
            if count != length:
                raise ValueError("inconsistent solver overlay width")
            borrowers.append(k)

    def filled(self, given: dict) -> list[torch.Tensor]:
        """The arrays with memory: that ``given`` for some places."""
        if not self._shared.isdisjoint(given):
            raise ValueError("solver overlay would replace a supplied buffer")
        made = {i: _plain(t) for i, t in given.items()}
        for first, (count, borrowers) in self._blocks.items():
            n, shape = self.buffers[first].numel(), self.buffers[first].shape
            size = max(count * n, max(self.buffers[k].numel() for k in borrowers))
            block = torch.empty(size, dtype=self.dtype, device=self.device)
            for j in range(count):
                made[first + j] = block[j * n : (j + 1) * n].view(shape)
            for k in borrowers:
                b = self.buffers[k]
                made[k] = block[: b.numel()].view(b.shape)
        for i, b in enumerate(self.buffers):
            if i not in made and i not in self.within:
                made[i] = torch.empty(b.shape, dtype=b.dtype, device=self.device)
        for k, (i, first) in self.within.items():
            b = self.buffers[k]
            made[k] = made[i].reshape(-1)[first : first + b.numel()].view(b.shape)
        return [made[i] for i in range(len(self.buffers))]

    def new(self, shape) -> int:
        if any(b.device.type != "meta" for b in self.buffers):
            raise RuntimeError("a list has no memory for another array while it runs")
        return self.add(torch.empty(tuple(shape), dtype=self.dtype, device="meta"))


class Compiled:
    """A list of C++ with the programs of its operators, and arrays when it runs."""

    def __init__(self, plan: Plan, made, ahead: bool = False) -> None:
        self.list, self.device = made, plan.device
        #: The arrays' shapes; which of them the inputs are, and the outputs, with
        #: the input that is one; the inputs that a solve does not need, and those
        #: whose memory is this list's.
        self.cells, self.inputs, self.outputs, self.idle, self.spent, over = (
            made.places()
        )
        self.halves, self._light = made.halves(), frozenset(made.light())
        self._vectors, self._to_come, self._asked = made.vectors(), 0.0, -math.inf
        self._programs, self._views = {}, {}
        #: The places that its solve has at a time, if not all.
        self.few = plan.few if made.system() >= 0 else None
        # A run at a time: the arrays' places are its own.
        self._one = threading.Lock() if self.few is None else self.few.lock
        self.like = torch.empty((), dtype=plan.dtype, device=plan.device)
        self.like = self.like.expand(made.shape())
        linear = made.system()
        self.linear = None if linear < 0 else plan.whats[linear]
        self.pairs = plan.pairs
        ops = [
            plan.whats[at].H if adjoint else plan.whats[at]
            for at, adjoint in made.programs()
        ]
        self._takes = [*ops, *([] if self.linear is None else [plan.normal])]
        self.pool = _Cells(self.cells, plan.dtype, plan.device, over)
        with _stream.reserve(self.like, self.vectors), _stream.sharing():
            for op in ops:
                self._program(op)
            if self.few is not None:
                self._solves = _native.Apart(self.few, self.pool)
            elif self.linear is not None:
                self._prepare(plan.normal)
        views = tuple(ctypes.addressof(self._view(op)) for op in ops)
        self._ops, self._solve = ops, None
        # The number of each proximal step, or -1 - that for its derivative.
        self._which = [at for at, _ in made.steps()]
        self._steps = [
            plan.whats[at if at >= 0 else -1 - at].made(self.pool, k, ahead)
            for at, k in made.steps()
        ]
        if self.linear is not None:
            self._solve = self._system(plan.normal)
        solve = None if self._solve is None else ctypes.addressof(self._solve)
        buffers = ctypes.addressof(self.pool.pointers())
        # By the number of the operation: which step it is, the places that hold
        # nothing while it runs, and that of another copy of what it is given.
        self._called = {
            i: (at, *places)
            for at, (i, places) in zip(self._which, made.unused(), strict=True)
        }
        steps = tuple(ctypes.addressof(s.c) for s in self._steps)
        self.layer = ctypes.c_void_p(made.bind(views, solve, buffers, steps))

    @property
    def vectors(self) -> float:
        """The arrays like ``like`` that a run takes, with what its operators will."""
        now = time.monotonic()
        if now - self._asked >= _stream.RECHECK:
            with _stream.sharing():
                self._to_come = _stream.to_come(self.like, *self._takes)
            self._asked = now
        return self._vectors + self._to_come

    def _program(self, op) -> _native.Program:
        if id(op) not in self._programs:
            self._programs[id(op)] = _native._program(op, self.pool)
        return self._programs[id(op)]

    def _view(self, op):
        """The C view of a program, once all the arrays are known."""
        if id(op) not in self._views:
            self._views[id(op)] = self._programs[id(op)].struct()
        return self._views[id(op)]

    def _prepare(self, normal) -> None:
        linear, pool, shape = self.linear, self.pool, self.cells[0]
        self._grid, self._terms = _native.differences(shape, linear.G, self.pairs)
        self._t = pool.temporary(shape) if self._terms else -1
        self._z = -1 if linear.precond is None else pool.temporary(shape)
        for op in (normal, *self._terms):
            self._program(op)
        if linear.precond is not None:
            self._program(linear.precond.op)

    def _system(self, normal) -> _native.System:
        linear = self.linear
        if self.few is not None:
            self._where = _native._Program(None, self.pool.pointers())
            system = _native.System(ctypes.pointer(self._where))
            system.t = system.z = -1
            system.parts = ctypes.pointer(self._solves.parts)
            return system
        terms = (_native._Program * max(len(self._terms), 1))(
            *[self._view(t) for t in self._terms]
        )
        inverse = None
        if linear.precond is not None:
            inverse = ctypes.pointer(self._view(linear.precond.op))
        n = ctypes.pointer(self._view(normal))
        system = _native.System(
            *(n, terms, len(self._terms), 0.0, 0.0, self._t, self._z, inverse)
        )
        if self._grid is not None:
            system.grid = ctypes.pointer(self._grid)
        return system

    def _open(self, inputs: list) -> None:
        """Of the ``_Packed`` ones among the inputs, those stay as they are that every
        pass can read so."""
        packed = [isinstance(t, _Packed) for t in inputs]
        for i, (t, on) in enumerate(zip(inputs, packed, strict=True)):
            if on and i in self._light:
                inputs[i] = t.tensor
            elif on:
                packed[i], inputs[i] = False, _native.unhalve(*t)
        if self._light:
            self.list.pack(tuple(packed))

    def run(self, values, inputs, drawn: dict | None = None) -> list[torch.Tensor]:
        """The outputs' arrays.  ``drawn``: the random shifts by proximal step, which
        a list with their derivatives reads and another one writes."""
        with self._one:
            inputs = inputs if isinstance(inputs, list) else list(inputs)
            return self._run(values, inputs, drawn)

    def _shuffle(self, turns: int, drawn: dict | None) -> None:
        for at, s in zip(self._which, self._steps, strict=True):
            if at < 0:
                s.shuffle(1, (drawn or {}).get(-1 - at))
                continue
            s.shuffle(turns)
            if drawn is not None and s._draw is not None:
                drawn[at] = s.shifts

    def _set(self, values) -> None:
        rho, linear = self.list.set(values, WITHIN.get()), self.linear
        if linear is not None and linear.precond is not None:
            linear.precond.set(rho, rho * linear.identities)

    @contextlib.contextmanager
    def _arrays(self, given: dict):
        """Within, every array has its memory: that ``given`` for some places."""
        pool, empty = self.pool, self.pool.buffers
        # Only an operator that Python starts asks what memory there is.
        programs = list(self._programs.values())
        if self.few is not None:
            programs.append(self._solves.program)
        if all(p.native for p in programs):
            room = contextlib.nullcontext()
        else:
            room = _stream.reserve(self.like, self.vectors)
        with room, _stream.sharing():
            pool.buffers = pool.filled(given)
            try:
                for i, b in enumerate(pool.buffers):
                    pool._pointers[i] = b.data_ptr()
                yield
            finally:
                pool.buffers, pool.error = empty, None

    def repeat(
        self,
        inputs,
        state,
        values,
        count: int,
        still: float,
        beside=0.0,
        mixing=None,
        drawn=None,
        priors=(),
        wide=False,
    ):
        """See ``Plan.repeat``: the ``inputs`` of the list, of which those numbered
        ``state`` are the last turn's arrays.  ``beside``: the square of the norm of
        what else belongs to them where the list measures how far it goes.  ``wide``:
        those that are in halves are wanted too, as ``Rough``."""
        sizes = [math.prod(self.cells[self.inputs[k]]) for k in self.idle]
        sizes = [size / max(self.like.numel(), 1) for size in sizes]
        if sizes and _stream.apart(self.like, self.vectors, self.device, sizes):
            return None
        with self._one:
            inputs = list(inputs)
            self._open(inputs)
            self._set(values[0])
            within, mix = WITHIN.get(), None if mixing is None else mixing.address
            self.list.turns(tuple(values), count, still, within, beside, mix)
            given = dict(zip(self.inputs, inputs, strict=True))
            for k in self.halves:  # all zero, see ``roughly``
                at = self.inputs[k]
                if not inputs[k].is_meta:
                    inputs[k].untyped_storage().resize_(0)
                given[at] = self.like.new_zeros(self.cells[at])
            pool = self.pool
            with self._arrays(given):
                pool.moves = len(self.cells)
                self._shuffle(count, drawn)
                try:
                    with self._calls(priors):
                        _native._launch("layer", pool, self.layer)
                    made = [
                        (
                            torch.empty(inputs[k].shape, device="meta")
                            if k in self.halves and not wide
                            else pool.at(self.inputs[k])
                        )
                        for k in state
                    ]
                finally:
                    pool.moves = 0
            for i, k in enumerate(state if wide else ()):
                if k in self.halves:
                    how = self.list.unit(), tuple(inputs[k].shape)
                    made[i] = _native.Rough(made[i], *how)
            return made, self.list.done()

    @property
    def address(self) -> int:
        return self.layer.value

    @property
    def system(self):
        return self._solve

    def solver(
        self,
        given: dict,
        turns: int,
        skip: bool,
        priors,
        launch,
        monitor=None,
        drawn=None,
    ):
        """Runs as a solver, of which ``self.list`` knows all but the arrays ``given``
        by place.  Its priors are applied ``turns`` times, but with ``skip`` for the
        first.  The arrays of its inputs at the end.  ``drawn``: the random shifts of
        the run that this one goes on from, by step, and how many are used."""
        pool = self.pool
        with self._arrays(given):
            pool.moves = len(self.cells)
            for k, s in enumerate(self._steps):
                if drawn is None:
                    s.shuffle(turns, skip=skip)
                else:
                    s.follow(drawn[0][k], drawn[1])
            if monitor is not None:
                shown = _native.WATCH(
                    lambda _context, i, at: pool.guard(lambda: monitor(i, pool.at(at)))
                )
                self.list.watch(ctypes.cast(shown, ctypes.c_void_p).value)
            try:
                with self._calls(priors):
                    launch(pool, self)
                return [pool.at(k) for k in self.inputs]
            finally:
                pool.moves = 0
                if monitor is not None:
                    self.list.watch(None)

    def drawn(self) -> list:
        """The random shifts of its steps, for another ``solver``."""
        return [s.drawn() for s in self._steps]

    @contextlib.contextmanager
    def _calls(self, priors):
        """Within, the steps that are not C++ are those of ``priors``."""
        if not any(priors):
            yield
            return
        pool = self.pool

        def step(turn: int, op: int, near: int, z: int, t: float) -> int:
            def call() -> None:
                what, unused, same = self._called[op]
                prior = priors[min(turn, len(priors) - 1)][what]
                x = None if near < 0 else pool.at(near)
                held = pool.at(z)
                if same < 0 or not _reads(prior) or held.device != self.device:
                    with pool.lent(unused):
                        at = None
                        if held.device == self.device:
                            pass
                        elif getattr(prior, "from_host", False):
                            _native._settle(self.device)
                        else:
                            at = held.to(self.device)
                        _native.called(prior, held, t, x, at)
                    return
                # A large one gives its memory to the prior, which has no need of it.
                with pool.lent((*unused, z)), _native.starting(prior, x):
                    out = prior.prox(pool.at(same), t)
                pool.at(z).data.copy_(out)  # as in ``called``

            return pool.guard(call)

        function = _native.CALLED(step)
        self.list.calls(ctypes.cast(function, ctypes.c_void_p).value)
        token = _CALLING.set(True)
        try:
            yield
        finally:
            _CALLING.reset(token)
            self.list.calls(None)

    def _run(self, values, inputs, drawn):
        self._open(inputs)
        self._set(values)
        pool, waited = self.pool, set()
        if self.idle:
            sizes = [inputs[k].numel() * inputs[k].element_size() for k in self.idle]
            size = max(self.like.numel() * self.like.element_size(), 1)
            sizes = [n / size for n in sizes]
            count = _stream.apart(self.like, self.vectors, self.device, sizes)
            waited = set(self.idle[:count])
        for k in waited:
            t = inputs[k]
            host = _native._room(t, self.device, t.shape, apart=True)
            host.copy_(inputs[k], non_blocking=True)
            inputs[k].untyped_storage().resize_(0)
            inputs[k] = host
        given = dict(zip(self.inputs, inputs, strict=True))
        with self._arrays(given):
            self._shuffle(1, drawn)
            _native._launch("layer", pool, self.layer)
            made = [pool.buffers[at] if k < 0 else inputs[k] for at, k in self.outputs]
            if waited:
                _native._settle(self.device)
                pool.buffers = []  # the vectors go before results come back
                made = [t.to(self.device) for t in made]
            results = {at for at, _ in self.outputs}
            for k in self.spent:  # what no result took
                if k not in waited and self.inputs[k] not in results:
                    inputs[k].untyped_storage().resize_(0)
        return made


# --- which of the two -----------------------------------------------------------------


def tape(normal, like: torch.Tensor, plans: dict, arrays: Sequence, native=True):
    """What a step of a block on ``arrays`` is described to."""
    # Neither ``torch.func`` nor a compiler that traces has addresses to give.
    wrapped = torch._C._are_functorch_transforms_active()
    if not native or wrapped or _native.library(like) is None:
        return Plain(normal)
    if _call.extension() is None:
        return Plain(normal)
    seen = [v for v in arrays if isinstance(v, torch.Tensor)]
    if any(v.dtype != like.dtype or v.device != like.device for v in seen if v.dim()):
        return Plain(normal)
    if fwAD._current_level >= 0 and any(
        fwAD.unpack_dual(v).tangent is not None for v in seen
    ):
        return Plain(normal)
    return Native(normal, like, plans)


__all__ = ["LinearSolve", "Native", "Plain", "tape"]
