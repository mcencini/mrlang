"""A step of a proximal solver written once: run in C++, with its gradient.

A block (``_blocks.py``) describes its step to a *tape*: apply an operator,
combine vectors, a proximal step, a linear solve.  ``Native`` collects what it is
told and runs it as one list in C++ (``runtime/layers.h``), and one node of
PyTorch's graph.  The gradient is not written by hand for each solver: every
operation has a transpose, and the backward pass is their list, from last to
first.  It keeps only what the transposes read, which for most steps is one
array for each prior.

A prior that C++ does not know, such as a network, ends the list: it is an
ordinary PyTorch module between two of them, with a graph of its own.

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
import weakref
from collections.abc import Sequence

import torch
from torch.autograd import forward_ad as fwAD
from torch.autograd.function import once_differentiable

from . import _native, _stream
from ._autograd import live, recorded
from ._field import Strained
from ._infimal import Pair, _Symbol
from ._linop import Gradient, LinearOperator, bare
from ._solvers import _penalised

RUN, SUM, SHRINK, CLAMP, TANGENT, MASK, DOT, SOLVE = range(8)
LIFT, DROP, SWEEP, NORM = range(8, 12)
PROX = -1  # a proximal step that PyTorch runs: in a ``Listing`` only
TERMS = 4
SMALL = 1 << 18  # entries of an image whose plans its operator keeps
PLANS = 64  # of one operator, or one run
ALONE: dict = {}  # the plans of lists without an operator, which hold no arrays
READY = 3  # a solve whose residual at the start is known


class Op(ctypes.Structure):
    """Mirrors ``Op`` in runtime/layers.h."""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("terms", ctypes.c_int32),
        ("input", ctypes.c_int32 * TERMS),
        ("out", ctypes.c_int32),
        ("dual", ctypes.c_int32),
        ("c", ctypes.c_double * TERMS),
        ("t", ctypes.c_double),
        ("lift", ctypes.c_double),
        ("size", ctypes.c_int64),
        ("program", ctypes.POINTER(_native._Program)),
        ("layout", ctypes.POINTER(_native.Layout)),
        ("system", ctypes.POINTER(_native.System)),
        ("result", ctypes.POINTER(ctypes.c_double)),
        ("grid", ctypes.POINTER(_native.Grid)),
        ("second", ctypes.POINTER(_native.Layout)),
        ("split", ctypes.c_int64),
        ("ratio", ctypes.c_double),
        ("part", ctypes.c_int32),
        ("padding", ctypes.c_int32),
    ]


class Halves:
    """The layouts of a shrinkage in two parts: the second begins at entry
    ``split``, with ``ratio`` times the threshold."""

    def __init__(self, first, second, split: int, ratio: float) -> None:
        self.first, self.second, self.split, self.ratio = first, second, split, ratio

    def __bytes__(self) -> bytes:
        rest = f"{self.split} {self.ratio}".encode()
        return bytes(self.first) + bytes(self.second) + rest


class Layer(ctypes.Structure):
    _fields_ = [
        ("ops", ctypes.POINTER(Op)),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("count", ctypes.c_int64),
        ("tol", ctypes.c_double),
        ("iters", ctypes.c_int64),
        ("check", ctypes.c_int64),
    ]


def compiled(prior, shape) -> tuple[int, object] | None:
    """The kind of a prior's proximal step in C++ and the layout of its
    magnitudes; None where PyTorch runs it."""
    from . import priors as P

    kind = type(prior)
    if kind is P.L2:
        return SUM, None
    if kind is P.NonNegative:
        return CLAMP, None
    if kind in (P.L1, P.TotalVariation):
        joint = prior.joint_axes if kind is P.L1 else prior._joint(len(shape))
        layout = _native.layout(shape, joint)
        return None if layout is None else (SHRINK, layout)
    if kind is P.TotalGeneralizedVariation:
        each = _native.pieces(prior, shape)
        layouts = [_native.layout(part, p.joint_axes) for _, part, p in each]
        if None in layouts:
            return None
        a, b = prior.alpha
        return SHRINK, Halves(*layouts, each[1][0], b / a)
    return None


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


def alone(t: torch.Tensor) -> bool:
    """Whether nothing but Python's one object refers to ``t`` or its memory: no
    view, no graph that saved it, no other place its gradient goes to."""
    if _ALONE is None or t.is_conj() or not t.is_contiguous():
        return False
    if t.numel() * t.element_size() != t.untyped_storage().nbytes():
        return False
    holders, seen = _ALONE
    if t._is_view():  # of what a function returned, which has nobody else either
        return _counts(t) == (holders, seen + 1) == _less_one(_counts(t._base))
    return _counts(t) == _ALONE


class LinearSolve:
    """The linear system of a step, ``normal + rho sum_j G_j^H G_j``, and how
    it is solved: ``iters`` conjugate gradient steps, or fewer to ``tol``."""

    def __init__(self, G, iters: int = 10, tol: float = 1e-5, precond=None) -> None:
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
        self.terms = [g.N for g in self.G if g is not None]
        self.identities = sum(g is None for g in self.G)
        some = [g for g in self.G if g is not None]
        self.operators = [g.N if type(g) is Pair else g for g in some]

    def key(self) -> tuple:
        """The same for systems that are, as long as their operators live."""
        parts = tuple(map(id, (*self.given, self.precond)))
        return parts, self.iters, self.tol

    def __repr__(self) -> str:
        return f"LinearSolve(iters={self.iters}, tol={self.tol:g})"


_WITHIN = contextvars.ContextVar("mrlang_solves_within", default=0.0)


@contextlib.contextmanager
def within(tol: float):
    """Linear solves in here stop at ``tol``, where their own tolerance is tighter:
    for who knows that fewer digits are enough this time."""
    token = _WITHIN.set(float(tol))
    try:
        yield
    finally:
        _WITHIN.reset(token)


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

    def lift(self, op: Strained, x=None, field=None):
        """``(grad x + v, E v)`` of an image and a field, or of one of them."""
        return op.full(x, field)

    def drop(self, op: Strained, w, field: bool = False):
        """The adjoint of ``lift``, for the image or the ``field``."""
        return op.pull(w) if field else op.H(w)

    def sweep(self, op: Strained, r, back: bool):
        """See ``Strained.sweep``."""
        return op.sweep(r, back)

    def prox(self, prior, v, step):
        """The proximal step of ``prior``."""
        prox = getattr(prior, "prox", prior)
        # A state is never changed, and a proximal step may work in place, also where
        # its size is learned and the network does not depend on it.
        return prox(v if recorded(v) else v.clone(), step)

    def split(self, prior, v, step):
        """The proximal step, and ``v`` less its result."""
        z = self.prox(prior, v, step)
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

    def finish(self, made):
        """The arrays of what a step made."""
        return made


# --- the description ------------------------------------------------------------------


class Value:
    """An array of the step: what a tape's operations take and return."""

    __slots__ = ("shape", "tensor", "at", "__weakref__")

    def __init__(self, shape, tensor=None, at=-1) -> None:
        self.shape, self.tensor, self.at = tuple(shape), tensor, at


class Node:
    """One operation on numbered arrays.  ``source`` is what goes in: pairs of
    a coefficient ``(factor, scalars)``, the scalars by number and multiplied,
    and an array."""

    def __init__(
        self, kind, out, source, *, dual=None, what=None, t=None, part=None
    ) -> None:
        self.kind, self.out, self.source, self.dual = kind, out, list(source), dual
        self.what = what  # the operator, the layout, or the linear system
        self.t = t  # a coefficient: the threshold, or a solve's rho
        self.point = None  # TANGENT, MASK: the array where, and
        self.lifted = False  # whether that is the shrinkage's result
        self.grad = None  # DOT, TANGENT: what the number belongs to
        self.start, self.started = None, False  # SOLVE
        # SOLVE that resumes: e and b, see ``Plain.resume``, or nothing after a NORM.
        self.known = None
        # LIFT: whether its first sources are an image and a field.  DROP: whether
        # it is the field's.  SWEEP: whether it goes back.  TANGENT: the entry it
        # begins at, of a shrinkage in parts.
        self.part = part

    def reads(self):
        extra = (self.point, self.start, *(self.known or ()))
        return [v for _, v in self.source] + [v for v in extra if v is not None]


ONE = (1.0, ())


def _times(a, b):
    return a[0] * b[0], a[1] + b[1]


class Native:
    """The operations of a step, collected and then run in C++."""

    def __init__(self, normal, like: torch.Tensor, plans: dict) -> None:
        self._normal, self.like, self.plans = normal, like, plans
        self.shared = _shared(normal, like)
        #: Arrays nobody reads after this step, by identity: the list that reads
        #: one writes into it, and ``gone`` has it then.
        self.spent: set[int] = set()
        self.gone: set[int] = set()
        #: Whether what it returns goes to a next step alone, gradients alike.
        self.inner = False
        #: The squares of ``moved``, the change's and the whole's, added; None:
        #: nobody asks.
        self.far: list[float] | None = None
        self._begin()

    def _begin(self) -> None:
        self.nodes: list[Node] = []
        self.shapes: list[tuple[int, ...]] = []
        self.inputs: list[torch.Tensor] = []
        self.known: dict[int, int] = {}  # the inputs' numbers, by identity
        self.scalars: list = []
        self.pending: list[weakref.ref] = []

    def _new(self, shape) -> int:
        self.shapes.append(tuple(shape))
        return len(self.shapes) - 1

    def _in(self, v) -> int:
        """The number of an array, one of the caller's or one of the tape's."""
        t = v.tensor if isinstance(v, Value) else v
        if t is None:
            return v.at
        self._there(t)
        if id(t) not in self.known:
            self.known[id(t)] = self._new(t.shape)
            self.inputs.append(t)
        return self.known[id(t)]

    def _there(self, t: torch.Tensor) -> None:
        if id(t) in self.gone:
            raise RuntimeError("a step read an array of the last one after its end")

    def _scalar(self, c):
        factor, c = c if isinstance(c, tuple) else (1.0, c)
        if isinstance(c, torch.Tensor):
            for k, other in enumerate(self.scalars):
                if other is c:
                    return factor, (k,)
        self.scalars.append(c)
        return factor, (len(self.scalars) - 1,)

    def _made(self, at: int) -> Value:
        v = Value(self.shapes[at], at=at)
        self.pending.append(weakref.ref(v))
        return v

    # --- operations, as in ``Plain`` ----------------------------------------------

    def sum(self, *terms):
        # A fixed zero, as of the last iterate without over-relaxation: not read, so
        # its array is free earlier.
        zero = [isinstance(c, float) and c == 0.0 for c, _ in terms]
        if not all(zero):
            terms = [term for term, none in zip(terms, zero, strict=True) if not none]
        source = [(self._scalar(c), self._in(v)) for c, v in terms]
        out = self._new(self.shapes[source[0][1]])
        self.nodes.append(Node(SUM, out, source))
        return self._made(out)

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
        if self._apart(op, v.shape):
            return op(self.materialize(v))
        if type(op) is Gradient and op.scaled:  # in one pass, where it can
            made = self._near(LIFT, op, op.oshape, [v], (True, False))
            if made is not None:
                return made
        at = self._in(v)
        out = self._new(getattr(op, "oshape", self.shapes[at]))
        self.nodes.append(Node(RUN, out, [(ONE, at)], what=op))
        return self._made(out)

    def _near(self, kind, op: Strained | Gradient, shape, given, part):
        """A pass over neighbours; None where the passes do not know its axes."""
        if _native.grid(op.ishape, op) is None:
            return None
        out = self._new(shape)
        source = [(ONE, self._in(v)) for v in given]
        self.nodes.append(Node(kind, out, source, what=op, part=part))
        return self._made(out)

    def lift(self, op: Strained, x=None, field=None):
        given = [v for v in (x, field) if v is not None]
        part = x is not None, field is not None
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

    def prox(self, prior, v, step):
        return self._prox(prior, v, step, False)[0]

    def split(self, prior, v, step):
        return self._prox(prior, v, step, True)

    def _prox(self, prior, v, step, dual: bool):
        shape = v.shape
        known = compiled(prior, shape)
        if known is None:
            w = self.materialize(v)
            z = Plain.prox(self, prior, w, step)
            return z, self.sum((1.0, w), (-1.0, z)) if dual else None
        kind, layout = known
        if kind == SUM:  # z = v / (1 + t)
            t = prior.weight * step
            u = self.sum((t / (1.0 + t), v)) if dual else None
            return self.sum((1.0 / (1.0 + t), v)), u
        w = self._in(v)
        z = self._new(shape)
        if kind == CLAMP:
            self.nodes.append(Node(CLAMP, z, [(ONE, w)]))
            z = self._made(z)
            return z, self.sum((1.0, v), (-1.0, z)) if dual else None
        u = self._new(shape) if dual else None
        t = prior.weight * step
        t = self._scalar(t * prior.alpha[0] if isinstance(layout, Halves) else t)
        self.nodes.append(Node(SHRINK, z, [(ONE, w)], dual=u, what=layout, t=t))
        return self._made(z), self._made(u) if dual else None

    def solve(self, b, rho, linear: LinearSolve, start=None):
        ops = self._normal, *linear.operators
        if any(self._apart(op, b.shape) for op in ops):
            b = self.materialize(b)
            start = None if start is None else self.materialize(start)
            return Plain(self._normal).solve(b, rho, linear, start)
        b = self._in(b)
        out = self._new(self.shapes[b])
        node = Node(SOLVE, out, [(ONE, b)], what=linear, t=self._scalar(rho))
        node.start = None if start is None else self._in(start)
        self.nodes.append(node)
        return self._made(out)

    def resume(self, b, terms, rho, linear: LinearSolve, start, e):
        ops = self._normal, *linear.operators
        if any(self._apart(op, b.shape) for op in ops):
            terms = [(c, self.materialize(v)) for c, v in terms]
            start = self.materialize(start)
            return Plain(self._normal).resume(b, terms, rho, linear, start, e)
        e, at = e.detach() if e.requires_grad else e, self._in(b)
        x = self.solve(self.sum((1.0, e), *terms), rho, linear, start)
        node = self.nodes[-1]
        node.known = self._in(e), at
        node.dual = self._new(b.shape)  # the residual at the end
        held = [(_less(c), v) for c, v in terms]
        return x, self.sum((1.0, self._made(node.dual)), *held)

    # --- running --------------------------------------------------------------------

    def moved(self, change, whole) -> None:
        if self.far is None or torch.is_grad_enabled():
            return
        for i, v in enumerate((self.sum(*change), whole)):
            node = Node(DOT, None, [(ONE, self._in(v))] * 2)
            node.grad = (1.0, i)
            self.nodes.append(node)

    def finish(self, made):
        """The arrays of what a step made: in dictionaries, tuples, or alone."""
        self._run([v for v in _values(made) if v.tensor is None])
        return _arrays(made)

    def materialize(self, v) -> torch.Tensor:
        """One array now.  Others that the step still refers to are made too."""
        if isinstance(v, torch.Tensor):
            self._there(v)
            return v
        if v.tensor is None:
            self._run([w for r in self.pending if (w := r()) is not None])
        return v.tensor

    def _run(self, wanted: list[Value]) -> None:
        if not wanted:
            return
        unique = list({v.at: v for v in wanted})
        learned = [
            isinstance(s, torch.Tensor) and s.requires_grad for s in self.scalars
        ]
        if not torch.is_grad_enabled():
            learned = [False] * len(learned)
        given = None
        if any(learned):
            pairs = zip(self.scalars, learned, strict=True)
            given = _stacked([s for s, on in pairs if on])
        values = _numbers(self.scalars)
        constant = self.known.get(id(self.like))
        normal, plans = self._normal, self.plans
        if self.shared is not None and all(_lasting(n, normal) for n in self.nodes):
            normal, plans = self.shared
            for n in self.nodes:
                n.what = normal if n.what is self._normal else n.what
        key = (
            (id(normal), self.like.dtype, self.like.device, _stream._SETTINGS.get()),
            constant,
            tuple(self.shapes),
            tuple(unique),
            tuple(learned),
            tuple(
                (
                    (
                        n.kind,
                        tuple(n.source),
                        n.t,
                        n.start,
                        n.known,
                        n.what.key() if n.kind == SOLVE else id(n.what),
                        n.dual,
                        n.part,
                    )
                    if n.kind != SHRINK
                    else (n.kind, n.source[0][1], n.t, n.dual, bytes(n.what))
                )
                for n in self.nodes
            ),
        )
        plan = plans.get(key)
        if plan is None:
            plan = Plan(
                *(normal, self.nodes, self.shapes),
                *(len(self.inputs), unique, learned, self.like),
                constant,
            )
            while len(plans) >= PLANS:
                plans.pop(next(iter(plans)))
            plans[key] = plan
        needs = tuple(torch.is_grad_enabled() and t.requires_grad for t in self.inputs)
        spent = tuple(id(t) in self.spent and alone(t) for t in self.inputs)
        self.gone |= {id(t) for t, on in zip(self.inputs, spent, strict=True) if on}
        if any(needs) or given is not None:
            how = plan, needs, spent, self.inner, values
            made = _Step.apply(*how, given, *self.inputs)
        else:
            made, _, numbers = plan.forward((), values, self.inputs, spent)
            asked = [n.grad[1] for n in self.nodes if n.kind == DOT]
            for i, number in zip(asked, numbers, strict=True):
                self.far[i] += number
        found = dict(zip(unique, made, strict=True))
        for v in wanted:
            v.tensor = found[v.at]
        self._begin()


def _shared(normal, like):
    """A handle on ``normal`` and the plans it keeps from one run to the next, for
    small images: there to make them again takes longer than a step.  None for large
    ones, whose plans depend on the memory that is free."""
    if normal is None:
        return None, ALONE
    small = like.numel() <= SMALL and isinstance(normal, LinearOperator)
    if not small or live(normal):
        return None
    kept = normal._kept
    if "tape" not in kept:
        kept["tape"] = bare(normal), {}
    return kept["tape"]


def _lasting(n: Node, normal) -> bool:
    """Whether what an operation refers to may be kept with ``normal``: that itself,
    or something small that the prior keeps."""
    if n.kind == SOLVE:
        return n.what.precond is None and all(
            g is None or type(g) in (Gradient, Strained, Pair) for g in n.what.given
        )
    if n.kind != RUN or n.what is normal:
        return True
    return type(getattr(n.what, "op", n.what)) in (Gradient, _Symbol)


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


def _number(c, values) -> float:
    """A coefficient's value."""
    out = c[0]
    for k in c[1]:
        out *= values[k]
    return out


def _stacked(scalars) -> torch.Tensor:
    """Scalar tensors as one, on their device if they share it."""
    devices = {s.device for s in scalars}
    device = devices.pop() if len(devices) == 1 else torch.device("cpu")
    return torch.stack([s.reshape(()).double().to(device) for s in scalars])


def _numbers(scalars) -> list[float]:
    """The values of numbers and scalar tensors: one transfer for all."""
    tensors = [s.detach() for s in scalars if isinstance(s, torch.Tensor)]
    read = iter(_stacked(tensors).tolist() if tensors else ())
    return [next(read) if isinstance(s, torch.Tensor) else float(s) for s in scalars]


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

    def _prox(self, prior, v, step, dual: bool):
        if compiled(prior, v.shape) is not None:
            before = len(self.nodes)
            made = super()._prox(prior, v, step, dual)
            for n in self.nodes[before:]:
                if n.kind in (SHRINK, CLAMP):
                    n.prior = prior
            return made
        node = Node(PROX, self._new(v.shape), [(ONE, self._in(v))])
        node.prior = prior
        self.nodes.append(node)
        z = self._made(node.out)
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
        keep = [v for v, n in names.items() if n.endswith("'")]
        values, out, inner = _numbers(self.scalars), [], 0
        kinds = {RUN: "operator", SUM: "combine", SOLVE: "solve"}
        kinds |= {LIFT: "lift", DROP: "drop", SWEEP: "sweep"}
        for n in simplified(self.nodes, keep):
            writes = [v for v in (n.out, n.dual) if v is not None]
            for v in (*n.reads(), *writes):
                if v not in names:
                    inner += 1
                    names[v] = f"%{inner}"
            what = getattr(n, "prior", n.what)
            alive = isinstance(what, LinearOperator) and live(what)
            made_by = Operation(
                kinds.get(n.kind, "prox"),
                tuple(names[v] for v in n.reads()),
                tuple(names[v] for v in writes),
                tuple(_number(c, values) for c, _ in n.source),
                what,
                n.kind != PROX and not alive,
                tuple(self.shapes[v] for v in writes),
            )
            out.append(made_by)
        return out


# --- a list and its transpose ---------------------------------------------------------


class _Step(torch.autograd.Function):
    """A list as one node of PyTorch's graph."""

    @staticmethod
    def forward(ctx, plan, needs, spent, owned, values, given, *inputs):
        ctx.set_materialize_grads(False)
        ctx.owned = owned
        ctx.plan, ctx.needs, ctx.values = plan, needs, values
        ctx.device = None if given is None else given.device
        made, saved, _ = plan.forward(plan.saved(needs), values, inputs, spent)
        ctx.aside = [_stream.aside(t) for t in saved]
        stay = zip(saved, ctx.aside, strict=True)
        ctx.save_for_backward(*(t if away is None else None for t, away in stay))
        return tuple(made)

    @staticmethod
    @once_differentiable  # `block.native = False` records every operation
    def backward(ctx, *grads):
        given = tuple(g is not None for g in grads)
        if not any(given):
            return (None,) * (6 + len(ctx.needs))
        # Gradients from the step after this one, which only this one reads.
        spent = tuple(ctx.owned and alone(g) for g in grads if g is not None)
        if len({id(g) for g in grads if g is not None}) < len(spent):
            spent = ()
        grads = [g.resolve_conj().contiguous() for g in grads if g is not None]
        saved = [
            (
                t
                if away is None
                else away.to(ctx.plan.device, non_blocking=True, copy=True)
            )
            for t, away in zip(ctx.saved_tensors, ctx.aside, strict=True)
        ]
        numbers, made = ctx.plan.backward(
            ctx.needs, given, ctx.values, saved, grads, spent, None not in ctx.aside
        )
        if ctx.device is not None:
            numbers = torch.tensor(numbers, dtype=torch.float64, device=ctx.device)
        else:
            numbers = None
        made = iter(made)
        made = [next(made) if n else None for n in ctx.needs]
        return None, None, None, None, None, numbers, *made


class Plan:
    """A step's list: the arrays by number, the ``inputs`` first given and those
    it returns, and the lists that were compiled for it."""

    def __init__(
        self, normal, nodes, shapes, inputs, outputs, learned, like, constant=None
    ) -> None:
        self.normal, self.nodes = normal, nodes
        self.constant = constant  # the number of an array every step has
        self.mixed: dict = {}  # by ``needs``, see ``_pair``
        self.shapes, self.outputs = list(shapes), outputs
        made = {v for n in nodes for v in (n.out, n.dual) if v is not None}
        self.inputs = [v for v in range(len(shapes)) if v not in made]
        assert len(self.inputs) == inputs
        self.learned = learned
        self.dtype, self.device = like.dtype, like.device
        self._forward: dict = {}
        self._backward: dict = {}

    def forward(self, saved, values, inputs, spent=()):
        """The outputs, the arrays ``saved`` for the transpose, and the numbers the
        list has.  Inputs that are ``spent`` lose their values."""
        if not any(spent):
            spent = ()
        if (saved, spent) not in self._forward:
            nodes, shapes, keep = list(self.nodes), list(self.shapes), [*self.outputs]
            for v in saved:
                if isinstance(v, tuple):  # a sum that only the transpose reads
                    terms, v = v, len(shapes)
                    shapes.append(shapes[terms[0][1]])
                    reads = {w for _, w in terms}
                    at = [i for i, n in enumerate(nodes) if {n.out, n.dual} & reads]
                    node = Node(SUM, v, [((c, ()), w) for c, w in terms])
                    nodes.insert(max(at, default=-1) + 1, node)
                keep.append(v)
            made = Compiled(self, nodes, shapes, self.inputs, keep, spent)
            self._forward[saved, spent] = made
        made, numbers = self._forward[saved, spent].run(values, inputs)
        count = len(self.outputs)
        return made[:count], made[count:], list(numbers)

    def saved(self, needs) -> tuple:
        """What the transpose reads: arrays the step had, by their number, and
        sums of them, by their terms."""
        return self._transposed(needs, (True,) * len(self.outputs))[1]

    def backward(self, needs, given, values, saved, grads, spent=(), fresh=False):
        """``fresh``: ``saved`` are copies that nobody else reads."""
        spent = spent if any(spent) else ()
        run, wanted, scalars = self._transposed(needs, given, spent, fresh)
        have = dict(zip(self.saved(needs), saved, strict=True))
        made, numbers = run.run(values, [*(have[v] for v in wanted), *grads])
        at = {k: i for i, k in enumerate(k for k, on in enumerate(self.learned) if on)}
        out = [0.0] * len(at)
        for (factor, k), number in zip(scalars, numbers, strict=True):
            out[at[k]] += factor * number
        return out, [None if m is None else made[m] for m in run.places]

    def _transposed(self, needs, given, spent=(), fresh=False):
        key = needs, given, spent, fresh
        if key not in self._backward:
            self._backward[key] = transpose(self, needs, given, spent, fresh)
        return self._backward[key]


def transpose(plan: Plan, needs, given, spent=(), fresh=False):
    """The list that turns the gradients of the outputs, where ``given``, into
    those of the inputs that ``needs`` them and of the learned scalars; the
    arrays of the step it reads, and what its numbers belong to."""
    shapes, nodes, scalars = [], [], []
    learned = plan.learned
    # What a gradient has to reach: values that depend on something learned.
    moving = {v for v, on in zip(plan.inputs, needs, strict=True) if on}

    def moves(c) -> bool:
        return any(learned[k] for k in c[1])

    for n in plan.nodes:
        inside = any(v in moving or moves(c) for c, v in n.source)
        inside = inside or (n.known is not None and n.known[1] in moving)
        if inside or (n.t is not None and moves(n.t)):
            moving |= {n.out, n.dual} - {None}

    def new(shape) -> int:
        shapes.append(tuple(shape))
        return len(shapes) - 1

    held: dict = {}  # arrays of the step, or sums of them, by their number here

    def old(v) -> int:
        if v not in held:
            held[v] = new(plan.shapes[v[0][1] if isinstance(v, tuple) else v])
        return held[v]

    # The gradient of scalar ``k`` is a sum of ``c Re <a, v>`` over arrays ``v`` of
    # the step.  Those with the same ``a`` need only the sum of their ``c v``.
    dots: dict[tuple[int, int], list] = {}

    def dot(a: int, c, v: int, factor: float = 1.0) -> None:
        dots.setdefault((a, c[1][0]), []).append((factor * c[0], v))

    # The gradient of each array, as a sum that is not formed yet.
    to: dict[int, list] = {}

    def add(v: int, terms) -> None:
        if v in moving and terms:
            to.setdefault(v, []).extend(terms)

    # Results of ``Strained`` or ``Gradient``, many images each, that are not formed:
    # the operator and what goes in, the image or the field.  A sum is one such result.
    lifts: dict[int, tuple] = {}
    joined: dict = {}

    def total(terms, shape) -> int:
        """A sum of arrays that are formed: maybe one there is already."""
        if len(terms) == 1 and terms[0][0] == ONE:
            return terms[0][1]
        out = new(shape)
        nodes.append(Node(SUM, out, terms))
        return out

    # Neither of the next two may call the other: they would be a cycle.
    def joint(terms) -> list:
        """The terms, with those of ``lifts`` as one array, formed now."""
        found = [(c, *lifts[v]) for c, v in terms if v in lifts]
        for op in {id(f[1]): f[1] for f in found}.values():
            own = [(c, field, v) for c, o, field, v in found if o is op]
            size = own[0][0][0] or 1.0
            own = tuple(((c[0] / size, c[1]), field, v) for c, field, v in own)
            if (id(op), own) not in joined:
                both = [[(c, v) for c, f, v in own if f == on] for on in (False, True)]
                shapes_ = op.ishape, (len(op.axes), *op.ishape)
                joined[id(op), own] = [
                    total(some, shape) if some else None
                    for some, shape in zip(both, shapes_, strict=True)
                ]
            given = joined[id(op), own]
            out = new(op.oshape)
            source = [((size, ()), v) for v in given if v is not None]
            part = tuple(v is not None for v in given)
            nodes.append(Node(LIFT, out, source, what=op, part=part))
            terms = [(ONE, out), *(t for t in terms if t[1] not in lifts)]
        return terms

    def formed(terms, shape) -> int:
        return total(joint(terms), shape)

    incoming = []
    for v, on in zip(plan.outputs, given, strict=True):
        if on:
            incoming.append(new(plan.shapes[v]))
            add(v, [(ONE, incoming[-1])])

    for n in reversed(plan.nodes):
        shape = plan.shapes[n.out]
        terms, duals = to.pop(n.out, []), to.pop(n.dual, [])
        if not terms and not duals:
            continue
        if n.kind == SUM:
            own = [(c, v) for c, v in n.source if moves(c)]
            if own:
                a = formed(terms, shape)
                terms = [(ONE, a)]
                for c, v in own:
                    dot(a, c, v)
            for c, v in n.source:
                add(v, [(_times(c, b), w) for b, w in terms])
        elif n.kind == RUN:
            v = n.source[0][1]
            if v not in moving:
                continue
            factor = ONE
            if len(terms) == 1:  # A^H (c v) = c A^H v
                factor, terms = terms[0][0], [(ONE, terms[0][1])]
            out = new(plan.shapes[v])
            nodes.append(Node(RUN, out, [(ONE, formed(terms, shape))], what=n.what.H))
            add(v, [(factor, out)])
        elif n.kind in (SHRINK, CLAMP):
            w = n.source[0][1]
            # The dual is w less the result.
            pull = [*terms, *((_times((-1.0, ()), c), v) for c, v in duals)]
            pull = joint(pull)
            parts = [(n.what, 0, 1.0)]
            if isinstance(n.what, Halves):
                h = n.what
                parts = [(h.first, 0, 1.0), (h.second, h.split, h.ratio)]
            # An input is kept anyway; otherwise the result is, not another array.
            lifted = w not in plan.inputs
            for layout, start, ratio in parts:  # one after the other in its array
                out = new(shape)
                step = Node(TANGENT if n.kind == SHRINK else MASK, out, pull)
                step.what, step.part, step.lifted = layout, start, lifted
                step.point = old(n.out if lifted else w)
                if n.kind == SHRINK:
                    step.t = _times((ratio, ()), n.t)
                    if moves(n.t):
                        step.grad = (step.t[0], n.t[1][0])
                nodes.append(step)
                pull = [(ONE, out)]
            add(w, [(ONE, out), *duals])
        elif n.kind == DROP:
            v = n.source[0][1]
            if v in moving:
                out = new(plan.shapes[v])
                lifts[out] = n.what, bool(n.part), formed(terms, shape)
                add(v, [(ONE, out)])
        elif n.kind in (LIFT, SWEEP):
            y, fields = formed(terms, shape), [n.part]
            if n.kind == LIFT:
                fields = [i for i in (0, 1) if n.part[i]]
            for (_, v), field in zip(n.source, fields, strict=True):
                if v not in moving:
                    continue
                out = new(plan.shapes[v])
                if n.kind == LIFT:
                    back = Node(DROP, out, [(ONE, y)], part=bool(field))
                else:
                    back = Node(SWEEP, out, [(ONE, y)], part=not field)
                back.what = n.what
                nodes.append(back)
                add(v, [(ONE, out)])
        elif n.kind == SOLVE:
            if not terms:  # none from the residual it ends with
                continue
            out = new(shape)
            nodes.append(Node(SOLVE, out, terms, what=n.what, t=n.t))
            add(n.source[0][1], [(ONE, out)])
            if n.known is not None:  # its source has e in the place of b
                add(n.known[1], [(ONE, out)])
            if moves(n.t):  # K moves with rho: -Re <w, sum_j G_j^H G_j x>
                if n.what.identities:
                    dot(out, n.t, n.out, -float(n.what.identities))
                for term in n.what.terms:
                    image = new(shape)
                    nodes.append(Node(RUN, image, [(ONE, old(n.out))], what=term))
                    pair = Node(DOT, None, [(ONE, out), (ONE, image)])
                    pair.grad = (-n.t[0], n.t[1][0])
                    nodes.append(pair)

    _pair(plan, needs, nodes, dots, held, old)
    outputs, places = [], []
    for v, on in zip(plan.inputs, needs, strict=True):
        if not on:
            continue
        terms = to.get(v)
        if not terms:
            places.append(None)
            continue
        at = formed(terms, plan.shapes[v])
        places.append(len(outputs))
        outputs.append(at)
    scalars = [n.grad for n in nodes if n.grad is not None]
    inputs = [*held.values(), *incoming]
    run = Compiled(plan, nodes, shapes, inputs, outputs, (fresh,) * len(held) + spent)
    run.places = places
    return run, tuple(held), scalars


def _pair(plan: Plan, needs, nodes: list, dots: dict, held: dict, old) -> None:
    """The inner products ``dots`` of a transpose, behind what makes the array
    they share.  Where it keeps fewer arrays, a scalar's are one, with a sum that
    the step forms."""
    sums = {}
    for key, terms in dots.items():
        total: dict[int, float] = {}
        for c, v in terms:
            total[v] = total.get(v, 0.0) + c
        sums[key] = tuple(sorted((v, c) for v, c in total.items()))
    if needs not in plan.mixed:  # the first is for all outputs: the others follow it
        free = {v for v in held if not isinstance(v, tuple)} | {plan.constant}
        apart = {t: {v for v, _ in t} - free for t in sums.values()}
        mixed = {t for t, vs in apart.items() if len(vs) > 1}
        alone = {v for t, vs in apart.items() if t not in mixed for v in vs}
        fewer = len(mixed) + len(alone) < len(set().union(*apart.values()))
        plan.mixed[needs] = mixed if fewer else set()
    for (a, k), terms in sums.items():
        if terms in plan.mixed[needs]:
            pairs = [(1.0, old(tuple((c, v) for v, c in terms)))]
        else:
            pairs = [(c, old(v)) for v, c in terms]
        made = [i for i, n in enumerate(nodes) if n.out == a]
        for c, v in pairs:
            node = Node(DOT, None, [(ONE, a), (ONE, v)])
            node.grad = (c, k)
            nodes.insert(max(made, default=-1) + 1, node)


# --- a list in C++ --------------------------------------------------------------------


def simplified(nodes, keep) -> list[Node]:
    """The same list with fewer passes: a sum that only one other operation
    reads becomes part of the sum that goes into that."""
    nodes = [_copy(n) for n in nodes]
    keep = set(keep)
    while True:
        uses: dict[int, int] = {}
        for n in nodes:
            for v in n.reads():
                uses[v] = uses.get(v, 0) + 1
        made = {n.out: n for n in nodes if n.kind == SUM}
        # What nobody reads is not made.
        idle = [
            n
            for n in nodes
            if n.kind != DOT
            and n.grad is None
            and not any(v in uses or v in keep for v in (n.out, n.dual))
        ]
        if idle:
            nodes = [n for n in nodes if n not in idle]
            continue
        # A combination with (grad x + v, E v) is one pass with it.
        lifts = {
            n.out: n for n in nodes if n.kind == LIFT and len(n.source) == sum(n.part)
        }
        for n in nodes:
            if n.kind != SUM:
                continue
            at = [i for i, (_, v) in enumerate(n.source) if v in lifts]
            if len(at) != 1 or len(n.source) > 3:
                continue
            c, v = n.source[at[0]]
            if uses[v] > 1 or v in keep:
                continue
            inner = lifts[v]
            rest = [s for i, s in enumerate(n.source) if i != at[0]]
            n.source = [(_times(c, b), w) for b, w in inner.source] + rest
            n.kind, n.what, n.part = LIFT, inner.what, inner.part
            nodes.remove(inner)
            break
        else:
            lifts = None
        if lifts is not None:
            continue
        for n in nodes:
            if n.kind not in (SUM, SHRINK, TANGENT, MASK, SOLVE, PROX, SWEEP):
                continue
            for i, (c, v) in enumerate(n.source):
                inner = made.get(v)
                if inner is None or uses[v] > 1 or v in keep:
                    continue
                if len(n.source) + len(inner.source) - 1 > TERMS:
                    continue
                n.source[i : i + 1] = [(_times(c, b), w) for b, w in inner.source]
                nodes.remove(inner)
                break
            else:
                continue
            break
        else:
            return nodes


def _places(n: Node) -> list[int]:
    """Where the sources of an operation stand in an ``Op``."""
    if n.kind != LIFT:
        return list(range(TERMS))
    return [i for i in (0, 1) if n.part[i]] + [2, 3]


def _copy(n: Node) -> Node:
    new = Node(n.kind, n.out, n.source, dual=n.dual, what=n.what, t=n.t)
    vars(new).update(vars(n), source=new.source)
    return new


class _Cells(_native.Pool):
    """The arrays of a list, which have memory only while it runs."""

    def __init__(self, shapes, dtype, device) -> None:
        super().__init__(
            [torch.empty(s, dtype=dtype, device="meta") for s in shapes], device
        )

    def new(self, shape) -> int:
        return self.add(torch.empty(tuple(shape), dtype=self.dtype, device="meta"))


class Compiled:
    """A list of operations for C++, which gives every array it makes a
    place in memory for as long as somebody reads it."""

    def __init__(self, plan: Plan, nodes, shapes, inputs, outputs, spent=()) -> None:
        nodes, shapes = simplified(nodes, outputs), list(shapes)
        dtype, device = plan.dtype, plan.device
        self.inputs, self.outputs = list(inputs), list(outputs)
        spent = {v for v, on in zip(self.inputs, spent, strict=False) if on}
        self.spent = spent - set(self.outputs)  # their memory is this list's
        self.device = device
        steps = self._lower(nodes, shapes)
        self._place(steps, shapes)
        # What a solve does not need may wait for its end in host memory.
        at = next((i for i, s in enumerate(steps) if s.kind == SOLVE), len(steps))
        later = {v for s in steps[at + 1 :] for v in s.reads()}
        during = set(steps[at].reads()) if at < len(steps) else set()
        self.idle = [v for v in self.inputs if v in (self.spent & later) - during]
        pool = self.pool = _Cells(self.cells, dtype, device)
        own = set(range(len(self.cells))) - {self.cell[v] for v in self.inputs}
        entries = sum(math.prod(self.cells[k]) for k in own)
        self.vectors = entries / max(math.prod(shapes[0]), 1)
        self._programs, self._views = {}, {}
        self._one = threading.Lock()  # a run at a time: the arrays' places are its own
        like = torch.empty((), dtype=dtype, device=device)
        self.like = like.expand(shapes[0])
        solves = [s for s in steps if s.kind == SOLVE]
        if len(solves) > 1:
            raise ValueError("a step has at most one linear solve")
        self.linear = solves[0].what if solves else None
        with _stream.reserve(self.like, self.vectors):
            for s in steps:
                if s.kind == RUN:
                    self._program(s.what)
            if solves:
                self._prepare(plan.normal)
        self.numbers = (ctypes.c_double * max(len(steps), 1))()
        self.count = sum(s.grad is not None for s in steps)
        self.steps, at = steps, 0
        self.ops = (Op * max(len(steps), 1))()
        for o, s in zip(self.ops, steps, strict=False):
            o.kind, o.terms = s.kind, len(s.source)
            for i, (_, v) in zip(_places(s), s.source, strict=False):
                o.input[i] = self.cell[v]
            if s.kind == LIFT:
                o.terms = len(s.source) - sum(s.part)
                for i in (0, 1):
                    o.input[i] = o.input[i] if s.part[i] else -1
            if s.point is not None:
                o.input[0] = self.cell[s.point]
            o.out = -1 if s.out is None else self.cell[s.out]
            o.dual = -1 if s.dual is None else self.cell[s.dual]
            of = s.out if s.out is not None else s.source[0][1]
            o.size = math.prod(shapes[of])
            if s.kind in (SHRINK, TANGENT):
                halves = isinstance(s.what, Halves)
                o.layout = ctypes.pointer(s.what.first if halves else s.what)
                o.split = s.part or 0
                if halves:
                    o.second = ctypes.pointer(s.what.second)
                    o.split, o.ratio = s.what.split, s.what.ratio
            elif s.kind in (LIFT, DROP, SWEEP):
                s.grid = _native.grid(s.what.ishape, s.what)
                o.grid, o.size = ctypes.pointer(s.grid), math.prod(s.what.ishape)
                first = s.kind == LIFT and type(s.what) is Gradient
                o.part = int(first if s.kind == LIFT else s.part)
            if s.grad is not None:
                where = ctypes.addressof(self.numbers) + 8 * at
                o.result = ctypes.cast(where, ctypes.POINTER(ctypes.c_double))
                at += 1
            if s.kind == RUN:
                o.program = ctypes.pointer(self._view(s.what))
            elif s.kind == SOLVE:
                o.system = ctypes.pointer(self._system(plan.normal))
                o.terms = int(s.started)
                if s.known is not None:
                    o.terms = READY
                    o.input[0], o.input[1] = [self.cell[v] for v in s.known] or (-1, -1)  # fmt: skip # noqa: E501
        linear = self.linear
        self.layer = Layer(
            self.ops,
            pool.pointers(),
            len(steps),
            0.0 if linear is None else linear.tol,
            0 if linear is None else linear.iters,
            1,
        )

    def _lower(self, nodes, shapes) -> list[Node]:
        """Operations as C++ has them: a derivative and a solve work in place on
        a sum that is formed first, a clamp and an operator take one array."""
        steps = []
        for n in nodes:
            limit = 1 if n.kind in (RUN, CLAMP, DROP) else 2 if n.kind == DOT else TERMS
            while n.kind == SUM and len(n.source) > limit:
                part = Node(SUM, self._extra(shapes, n.out), n.source[:TERMS])
                steps.append(part)
                n.source[:TERMS] = [(ONE, part.out)]
            if (
                n.kind in (TANGENT, MASK, SHRINK, SOLVE, SWEEP)
                and len(n.source) > limit
            ):
                part = Node(SUM, self._extra(shapes, n.out), n.source)
                n.source = [(ONE, part.out)]
                while len(part.source) > limit:
                    first = Node(SUM, self._extra(shapes, n.out), part.source[:TERMS])
                    steps.append(first)
                    part.source[:TERMS] = [(ONE, first.out)]
                steps.append(part)
            if n.kind in (TANGENT, MASK, SWEEP):
                steps.append(Node(SUM, n.out, n.source))
                n.source = []
            elif n.kind == SOLVE:
                n.room = [self._extra(shapes, n.out) for _ in range(3)]  # r, p, q
                if n.dual is not None:
                    n.room[0] = n.dual
                if n.known:
                    # The right side by itself, as its norm is what the tolerance is
                    # of: then nobody needs e beside the residual made of it.
                    e, b = n.known
                    if e in (v for _, v in n.source):
                        n.known = ()
                        whole = [(c, b if v == e else v) for c, v in n.source]
                        if n.what.tol > 0:
                            steps.append(Node(NORM, None, whole))
                steps.append(Node(SUM, n.room[0], n.source))
                start = [] if n.start is None else [(ONE, n.start)]
                steps.append(Node(SUM, n.out, start))
                n.source, n.started, n.start = [], n.start is not None, None
            steps.append(n)
        return steps

    @staticmethod
    def _extra(shapes, like: int) -> int:
        shapes.append(shapes[like])
        return len(shapes) - 1

    def _place(self, steps, shapes) -> None:
        """The place of every array: those that are read for the last time leave
        theirs to the next of the same shape, a sum's already to its result.
        Conjugate gradients have the first four."""
        first, last = {}, {}
        for i, s in enumerate(steps):
            for v in (*s.reads(), s.out, s.dual, *getattr(s, "room", ())):
                if v is not None:
                    first.setdefault(v, i)
                    last[v] = i
        for v in (*self.inputs, *self.outputs):
            if v not in self.spent:
                last[v] = len(steps)
        self.cells: list[tuple[int, ...]] = []
        self.cell: dict[int, int] = {}
        busy: list[list[tuple[int, int]]] = []

        def occupy(v: int, k: int, span) -> None:
            if k == len(self.cells):
                self.cells.append(shapes[v])
                busy.append([])
            busy[k].append(span)
            self.cell[v] = k

        for s in steps:
            if s.kind == SOLVE:
                for v in (s.out, *s.room):
                    occupy(v, len(self.cells), (first[v], last[v]))
        for v in self.inputs:
            # One that nobody reads has a place too, not that of another input.
            first[v], end = -1, last.get(v, 0)
            # One that is spent lends its memory to a vector of the solve, whose
            # first value may be a sum with it.
            free = [
                k
                for k in range(len(self.cells) if v in self.spent else 0)
                if self.cells[k] == shapes[v]
                and all(
                    end < a or (end == a and steps[a].kind == SUM) for a, _ in busy[k]
                )
            ]
            occupy(v, free[0] if free else len(self.cells), (-1, end))
        for v in sorted(first, key=first.get):
            if v in self.cell:
                continue
            start, end = first[v], last[v]
            inside = steps[start].kind in (SUM, SHRINK, LIFT)

            def fits(k: int) -> bool:
                return self.cells[k] == shapes[v] and all(  # noqa: B023
                    b < start or end < a or (inside and a < b == start)  # noqa: B023
                    for a, b in busy[k]
                )

            near = [self.cell[w] for _, w in steps[start].source if w in self.cell]
            free = [k for k in (*near, *range(len(self.cells))) if fits(k)]
            occupy(v, free[0] if free else len(self.cells), (start, end))

    def _program(self, op) -> _native.Program:
        if id(op) not in self._programs:
            self._programs[id(op)] = _native.Program(op, self.pool)
        return self._programs[id(op)]

    def _view(self, op):
        """The C view of a program, once all the arrays are known."""
        if id(op) not in self._views:
            self._views[id(op)] = self._programs[id(op)].struct()
        return self._views[id(op)]

    def _prepare(self, normal) -> None:
        linear, pool, shape = self.linear, self.pool, self.cells[0]
        self._grid, self._terms = _native.differences(shape, linear.G)
        self._t = pool.temporary(shape) if self._terms else -1
        self._z = -1 if linear.precond is None else pool.temporary(shape)
        for op in (normal, *self._terms):
            self._program(op)
        if linear.precond is not None:
            self._program(linear.precond.op)

    def _system(self, normal) -> _native.System:
        linear = self.linear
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

    def run(self, values, inputs):
        """The outputs' arrays, and the numbers of the operations that have
        one."""
        with self._one:
            return self._run(values, inputs)

    def _run(self, values, inputs):
        for o, s in zip(self.ops, self.steps, strict=False):
            for i, (c, _) in zip(_places(s), s.source, strict=False):
                o.c[i] = _number(c, values)
            if s.kind in (SHRINK, TANGENT):
                o.t = _number(s.t, values)
                o.lift = o.t if s.lifted else 0.0
            elif s.kind == SOLVE:
                rho = _number(s.t, values)
                o.c[0], o.c[1] = rho, rho * s.what.identities
                if s.what.precond is not None:
                    s.what.precond.set(rho, o.c[1])
        if self.linear is not None:
            self.layer.tol = max(self.linear.tol, _WITHIN.get())
        pool = self.pool
        empty = pool.buffers
        count = 0
        if self.idle:
            sizes = [math.prod(self.cells[self.cell[v]]) for v in self.idle]
            sizes = [size / max(self.like.numel(), 1) for size in sizes]
            count = _stream.apart(self.like, self.vectors, self.device, sizes)
        inputs = list(inputs)
        for v in self.idle[:count]:
            k = self.inputs.index(v)
            host = _native._room(self.like, self.device, inputs[k].shape, apart=True)
            host.copy_(inputs[k], non_blocking=True)
            inputs[k].untyped_storage().resize_(0)
            inputs[k] = host
        waited = {self.cell[v] for v in self.idle[:count]}
        given = {self.cell[v]: t for v, t in zip(self.inputs, inputs, strict=True)}
        # Only an operator that Python starts asks what memory there is.
        if all(p.native for p in self._programs.values()):
            room = contextlib.nullcontext()
        else:
            room = _stream.reserve(self.like, self.vectors)
        with room:
            pool.buffers = [
                (
                    _plain(given[i])
                    if i in given
                    else torch.empty(b.shape, dtype=b.dtype, device=self.device)
                )
                for i, b in enumerate(empty)
            ]
            try:
                for i, b in enumerate(pool.buffers):
                    pool._pointers[i] = b.data_ptr()
                _native._launch("layer", pool, ctypes.byref(self.layer))
                back = dict(zip(self.inputs, inputs, strict=True))
                made = [
                    back[v] if v in back else pool.buffers[self.cell[v]]
                    for v in self.outputs
                ]
                if waited:
                    _native._settle(self.device)
                    pool.buffers = []  # the vectors go before results come back
                    made = [t.to(self.device) for t in made]
                results = {self.cell[v] for v in self.outputs}
                for v in self.spent:  # what no result took
                    if self.cell[v] not in results | waited:
                        back[v].untyped_storage().resize_(0)
            finally:
                pool.buffers, pool.error = empty, None
        return made, self.numbers[: self.count]


# --- which of the two -----------------------------------------------------------------


def tape(normal, like: torch.Tensor, plans: dict, arrays: Sequence, native=True):
    """What a step of a block on ``arrays`` is described to."""
    # Neither ``torch.func`` nor a compiler that traces has addresses to give.
    wrapped = torch._C._are_functorch_transforms_active()
    if not native or wrapped or _native.library(like) is None:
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
