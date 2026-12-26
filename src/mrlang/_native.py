"""Operators, priors and solver state as the C++ solvers take them
(runtime/solvers.h, whose structures the classes here mirror).

``Program`` turns what the planner decided to run for one application of an
operator into a list of steps between numbered buffers.  Compiled kernels are
called from C++ directly.  A step that has no such form (the NUFFT, a PyTorch
function, an operator the memory planner runs in slabs) is a callback here.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import functools
import itertools
import math
import os
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from . import _apply, _call, _lattice, _priors, _runtime, _stream
from ._algebra import Identity, Zero, _Block, _Scale
from ._autograd import plain
from ._field import Strained
from ._linop import (
    FFT,
    Gradient,
    LinearOperator,
    Mix,
    Multiply,
    Scattered,
    _Adjoint,
    fleeting,
    resolved,
    same,
)
from ._precond import around, bind
from ._runtime import (
    block_transform_library,
    host_settings,
    lines_ends,
    low_rank_library,
    runtime,
    solver_library,
    wavelet_library,
)

KERNEL, HOST, SCALE, ADD, LINES = range(5)
SPENDS, KEEPS = 1, 2  # how a kernel runs: `How` in runtime/solvers.h
APART = 2  # a start in host memory, as in runtime/solvers.h
INPUT, OUTPUT = -1, -2
CG_P = 2
#: The product K p, and once the residual has taken it, the preconditioned residual.
CG_Q = 3
MAX_ARGS, MAX_RANK = 160, 8


class Gather(ctypes.Structure):
    """A weight in another order of its axes.  Mirrors runtime/solvers.h."""

    _fields_ = [(n, ctypes.c_int64) for n in ("at", "rank", "bytes", "unit", "dims")]


class _Number(ctypes.Union):
    _fields_ = [("factor", ctypes.c_double), ("tune", ctypes.c_void_p)]


class Step(ctypes.Structure):
    """One step.  Mirrors ``Step`` in runtime/solvers.h."""

    _anonymous_ = ("number",)
    _fields_ = [
        ("fn", ctypes.c_void_p),
        ("args", ctypes.POINTER(ctypes.c_int64)),
        ("number", _Number),
        ("size", ctypes.c_int64),
        ("kind", ctypes.c_int32),
        ("count", ctypes.c_int32),
        ("output_slot", ctypes.c_int32),
        ("input", ctypes.c_int32),
        ("output", ctypes.c_int32),
        ("how", ctypes.c_int32),
        ("plain", ctypes.c_void_p),
        ("moves", ctypes.POINTER(ctypes.c_int64)),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("rank", ctypes.c_int64),
        ("gather", ctypes.POINTER(Gather)),
        ("begin", ctypes.c_int64 * 2),
    ]


_HOST = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
)


class Ends(ctypes.Structure):
    """What the loop asks of the kernel of its normal operator beyond the
    product.  Mirrors ``Ends`` in runtime/solvers.h."""

    _fields_ = [
        ("p", ctypes.c_void_p),
        ("parts", ctypes.c_void_p),
        ("lam", ctypes.c_double),
        ("size", ctypes.c_int64),
        ("count", ctypes.c_int32),
        ("done", ctypes.c_int32),
        ("b", ctypes.c_void_p),
        *[(n, ctypes.c_double) for n in ("of_p", "of_answer", "of_b")],
        ("entries", ctypes.c_int64),
        ("rho", ctypes.c_double),
        ("grid", ctypes.c_void_p),
        ("knows", ctypes.c_int32),
    ]


class _Program(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.POINTER(Step)),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("host", _HOST),
        ("context", ctypes.c_void_p),
        ("count", ctypes.c_int64),
        ("ends", ctypes.POINTER(Ends)),
    ]


class Pool:
    """The arrays of a solve, by the numbers the steps name them with.  All
    programs of a solve share one, and with it the intermediate arrays, since
    they never run at the same time."""

    def __init__(self, buffers: Sequence[torch.Tensor], device=None) -> None:
        self.buffers = list(buffers)
        self.dtype = self.buffers[0].dtype
        #: Where the loop runs; an array may be in page-locked memory instead.
        self.device = self.buffers[0].device if device is None else device
        self.free: list[int] = []
        self.between: set[int] = set()  # what holds nothing once a program has run
        self.error: BaseException | None = None
        self._pointers = None
        #: Memory nobody needs while a prior runs, lent to it (``lend``).
        self.spare: torch.Tensor | None = None

    @contextlib.contextmanager
    def lend(self):
        """The arrays in ``spare`` give their memory back to PyTorch, and have
        some again afterwards, maybe elsewhere; what is in them is lost."""
        if self.spare is None:
            yield
            return
        held = self.spare.untyped_storage()
        size, old = held.nbytes(), held.data_ptr()
        held.resize_(0)
        try:
            yield
        finally:
            held.resize_(size)
            for i, b in enumerate(self.buffers):
                at = self._pointers[i] or 0
                if old <= at < old + size:
                    self._pointers[i] = b.data_ptr()

    def at(self, i: int) -> torch.Tensor:
        """The array that is number ``i`` now."""
        return self.buffers[i]

    def add(self, t: torch.Tensor) -> int:
        self.buffers.append(t)
        return len(self.buffers) - 1

    def new(self, shape) -> int:
        shape = tuple(shape)
        return self.add(torch.empty(shape, dtype=self.dtype, device=self.device))

    def temporary(self, shape) -> int:
        """A buffer for ``shape``: a free one of that size, or a new one."""
        size = torch.Size(shape).numel()
        for i, b in enumerate(self.free):
            if self.buffers[b].numel() == size:
                del self.free[i]
                self.buffers[b] = self.buffers[b].view(tuple(shape))
                return b
        found = self.new(shape)
        self.between.add(found)
        return found

    def drop(self, i: int) -> None:
        """No step uses the array that is number ``i``."""
        self.buffers[i] = self.buffers[i].new_empty(0)
        self.free = [b for b in self.free if b != i]

    def pointers(self):
        """The addresses, once every array has been added."""
        if self._pointers is None or len(self._pointers) != len(self.buffers):
            self._pointers = (ctypes.c_void_p * len(self.buffers))(
                *[b.data_ptr() for b in self.buffers]
            )
        return self._pointers

    def guard(self, call: Callable) -> int:
        """Run a callback of the C++ loop.  An error stops the loop, and is
        raised again when that has returned."""
        try:
            with torch.no_grad():
                call()
            return 0
        except BaseException as error:
            self.error = error
            return 1

    def finish(self, result):
        """Raise what went wrong in a loop that returned ``result``."""
        if self.error is not None:
            raise self.error
        if self.device.type == "cuda":
            said = runtime("cuda").mrlang_cuda_last_error().decode()
            if said:
                raise RuntimeError(f"mrlang CUDA kernel failed: {said}")
        if result < 0:
            raise RuntimeError("a pass of the solver failed or could not be launched")
        return result


PLACES = -1


def _scattered(step, held: list) -> tuple[list[int], int] | None:
    """``step.words``, with a weight that lies in memory in another order of
    its axes (``_linop.Scattered``) as it is; None where there is none."""
    if not any(isinstance(w, Scattered) for w in step.weights):
        return None
    words = _call.blank(step.op.ishape)
    for w in step.weights:
        w = w.view if isinstance(w, Scattered) else resolved(w)
        held.append(w)
        words += _call.memref(w) if isinstance(w, torch.Tensor) else [int(w)]
    return words + _call.blank(step.op.oshape), len(words)


def _gather(step) -> Gather:
    at = 3 + 2 * len(step.op.ishape)
    for w in step.weights:
        if isinstance(w, Scattered):
            v, pair = w.view, int(not w.view.is_complex())
            size = v.element_size()
            return Gather(at, v.dim() - pair, size * (1 + pair), size, v.dim())
        w = resolved(w)
        at += 3 + 2 * w.dim() if isinstance(w, torch.Tensor) else 1
    raise AssertionError("no scattered weight")


def _moves(step, words: list[int], slot: int) -> list[int] | None:
    """What one place more along the first axis of the image changes in the
    arguments of a kernel, where each place is a problem of its own: no factor
    transforms or mixes along it.  0: nothing; ``PLACES``: it is their number;
    otherwise the bytes a pointer moves by.  None where they are not apart."""
    op = step.op
    rank, places = len(op.ishape), op.ishape[0]
    if op.oshape != op.ishape or rank < 2 or rank > MAX_RANK or places < 2:
        return None
    along = {}  # a weight's address: its axis of places, negative for none
    for f in op._factors():
        g = f.op if isinstance(f, _Adjoint) else f
        axis = len(g.oshape) - rank
        if axis < 0 or g.oshape[axis] != places or g.ishape[-rank] != places:
            return None
        if type(g) is FFT:
            if axis in g.axes or g._forward is not None:
                return None
        elif type(g) is Mix:
            # Its matrix has the last axes of the image but the mixed one.
            if not g.packed or g.places is not None or g.axis <= axis:
                return None
            if g.weights.dim() - 1 >= rank - 1:
                return None
            along[g.weights.data_ptr()] = -1
        elif isinstance(g, Multiply):
            w = resolved(fleeting(g) or g.weights)
            at = w.dim() - bool(g.pairs) - rank
            alike = at < 0 or w.shape[at] == 1
            along[w.data_ptr()] = -1 if alike else at
        else:
            return None
    moves = [0] * len(words)

    def array(at: int, dims: int, axis: int, size: int) -> None:
        moves[at] = moves[at + 1] = size * words[at + 3 + dims + axis]
        moves[at + 3 + axis] = PLACES

    array(0, rank, 0, 8)
    array(slot, rank, 0, 8)
    at = 3 + 2 * rank
    for w in step.weights:
        w = w.view if isinstance(w, Scattered) else resolved(w)
        if not isinstance(w, torch.Tensor):
            at += 1
            continue
        axis = along.get(w.data_ptr())
        if axis is None:
            return None
        if axis >= 0:
            array(at, w.dim(), axis, w.element_size())
        at += 3 + 2 * w.dim()
    return moves


def _pieces_of(op: _Block) -> list[tuple[int, int]] | None:
    """The first entries of what each term reads and writes; None where these do not
    lie one after the other, or nothing is written."""
    ends = []
    of = (op.iaxis, op.ishape, "ishape"), (op.oaxis, op.oshape, "oshape")
    for axis, shape, name in of:
        if axis is None:
            ends.append([0] * len(op.terms))
            continue
        if math.prod(shape[: range(len(shape))[axis]]) != 1:
            return None
        sizes = [math.prod(getattr(term, name)) for _, term in op.terms]
        ends.append(list(itertools.accumulate(sizes, initial=0))[:-1])
    if op.oaxis is not None and any(isinstance(t, Zero) for _, t in op.terms):
        return None
    return list(zip(*ends, strict=True))


class Program:
    """``op``, an operator or a function of a tensor, as steps between the
    arrays of ``pool``: the solver's own, and the intermediate ones, which are
    added here.  Make it inside ``_stream.reserve``, where the planner knows
    the solver's share of the memory."""

    def __init__(self, op, pool: Pool) -> None:
        self.pool, self.device = pool, pool.device
        self.steps: list[Step] = []
        self.calls: dict[int, tuple] = {}  # the host's steps, by number
        self.direct: set[int] = set()  # those that are given their output
        self.why: list[str] = []  # there are any
        #: What a generated line kernel is asked to do as it stores, where
        #: the operator is one.  Not measured on a card yet: opt-in.
        self.ends: Ends | None = None
        self._kept: list = [op]  # what the steps point into
        single = pool.dtype == torch.complex64 and self.device.type == "cpu"
        self._tune = host_settings() if single else None  # of the line kernels
        self._pieces: set[int] = set()  # steps on parts of arrays
        self._closed = False  # whether steps read arrays that only they know of
        first = len(pool.buffers)
        if isinstance(op, LinearOperator):
            self._add(op, INPUT, OUTPUT)
            self._spare(first)
        else:
            self._host(op, INPUT, OUTPUT, "a Python function")

    # --- building ---------------------------------------------------------------

    def _add(self, op: LinearOperator, x: int, y: int) -> None:
        if isinstance(op, _Block):
            sums = op.iaxis is None and op.oaxis is None
            found = [(0, 0)] * len(op.terms) if sums else _pieces_of(op)
            if found is not None:
                self._blocks(op, found, x, y)
                return
        if hasattr(op, "_as_steps") and self.pool.dtype == torch.complex64:
            self._closed = True
            op._as_steps(self, x, y)  # it knows its own
            return
        op = _lattice.stand_in(op, self.device, self.pool.dtype)
        apart = _apply._parts(op, self.device, self.pool.dtype) is not None
        split = None if apart else _stream.find_split(op)
        if split is not None and not _stream.choose(split, self.device).whole:
            self._through(op, x, y, "runs in slabs")
            return
        plan = _apply._plan(op, self.device, self.pool.dtype)
        # What only renames axes is no step: the next one reads the same array.
        steps = [s for s in plan.steps if not _apply._view(s.op)]
        if not steps:
            self._combine(SCALE, 1.0, x, y, op.oshape)
        last, at = len(steps) - 1, x
        for i, step in enumerate(steps):
            to = y if i == last else self.pool.temporary(step.op.oshape)
            if same(step.op, op) or not (
                _apply._is_part(step) or isinstance(step.op, _Block)
            ):
                self._one(step, at, to)
            else:
                self._add(step.op, at, to)
            if at >= 0 and i:
                self.pool.free.append(at)
            at = to

    def _one(self, step, x: int, y: int) -> None:
        op = step.op
        if isinstance(op, Identity):
            self._combine(SCALE, 1.0, x, y, op.ishape)
        elif isinstance(op, _Scale) and isinstance(op.value, float):
            self._combine(SCALE, op.value, x, y, op.ishape)
        elif _apply._native(op):
            _apply._check_precision(op, self.pool.dtype)
            if getattr(op, "_into", False):  # writes where the loop wants it
                self.direct.add(len(self.steps))
            self._host(op._apply_native, x, y, repr(op), op)
        else:
            self._kernel(step, x, y)

    def _blocks(self, op: _Block, found, x: int, y: int) -> None:
        """The terms, each from and to its part of the arrays: ``found`` has the
        first entries of these."""
        first = True  # of those that add up
        for (factor, term), at in zip(op.terms, found, strict=True):
            first = first or op.oaxis is not None
            if isinstance(term, Zero):
                continue
            begun = len(self.steps)
            self._term(op, factor, term, x, y, first)
            first = False
            if op.iaxis is None and op.oaxis is None:
                continue
            for i, step in enumerate(self.steps[begun:], begun):
                self._pieces.add(i)
                for end, b in enumerate((step.input, step.output)):
                    if b in (x, y):
                        size = self.pool.dtype.itemsize
                        step.begin[end] += at[b == y] * size
        if first:
            self._combine(SCALE, 0.0, x, y, op.oshape)

    def _term(self, op, factor, term, x: int, y: int, first: bool) -> None:
        shape = term.oshape
        if not isinstance(factor, float):
            # A complex factor: as the operator it makes with its term.
            self._host(
                lambda v, a=factor, t=term: _apply._run(t, v) * a,
                x,
                to := y if first else self.pool.temporary(shape),
                "a complex factor",
                term,
            )
            factor = 1.0
        elif isinstance(term, Identity):
            self._combine(SCALE if first else ADD, factor, x, y, shape)
            return
        else:
            to = y if first else self.pool.temporary(shape)
            self._add(term, x, to)
        if not first:
            self._combine(ADD, factor, to, y, shape)
            self.pool.free.append(to)
        elif factor != 1.0:
            self._combine(SCALE, factor, y, y, shape)

    def _spare(self, first: int) -> None:
        """Arrays between two kernels that need not be there: a kernel writes over an
        array that no later step reads, or adds its answer to the sum itself, if
        it says that it can (``_call.able``).  Buffers from ``first`` on that are
        in no step afterwards are given up."""
        if self._closed:
            return
        steps, between = self.steps, self.pool.between

        def dead(buffer: int, i: int) -> bool:
            """Whether no step reads what lies in ``buffer`` after step i."""
            for s in steps[i + 1 :]:
                adds = s.kind == ADD or s.how & KEEPS
                if s.input == buffer or (adds and s.output == buffer):
                    return False
                if s.output == buffer:
                    return True
            return True

        for i, s in enumerate(steps):
            if s.kind != KERNEL or not s.tune or i in self._pieces:
                continue
            can = _call.able(s.fn, s.args, s.count, s.tune)
            to = steps[i + 1] if i + 1 < len(steps) else None
            if (
                can & _call.ADDS
                and to is not None
                and i + 1 not in self._pieces
                and (to.kind, to.factor, to.input) == (ADD, 1.0, s.output)
                and s.output in between
                and dead(s.output, i + 1)
            ):
                s.output, s.how = to.output, s.how | KEEPS
                # Done.  It stays, with nothing to do: steps go by their numbers.
                to.input, to.size = to.output, 0
            if s.input in between and s.input != s.output and dead(s.input, i):
                s.how |= SPENDS
                size = self.pool.at(s.input).numel()
                alike = s.output in between and self.pool.at(s.output).numel() == size
                if can & _call.IN_PLACE and alike:
                    old, new = s.output, s.input
                    s.output = new
                    for later in steps[i + 1 :]:
                        if later.input == old:
                            later.input = new
                        if later.output == old:
                            later.output = new
        used = {b for s in steps for b in (s.input, s.output)}
        for b in range(first, len(self.pool.buffers)):
            if b not in used:
                self.pool.drop(b)

    def _combine(self, kind: int, factor: float, x: int, y: int, shape) -> None:
        size = torch.Size(shape).numel()
        self.steps.append(Step(None, None, (factor,), size, kind, 0, 0, x, y, 0))

    def _kernel(self, step, x: int, y: int) -> None:
        op, lines = step.op, getattr(step.fn, "lines", None)
        if lines is not None and step.fleeting:
            self._through(op, x, y, "has a weight written out for each run")
            return
        scattered = _scattered(step, self._kept)
        moves = scattered and _moves(step, *scattered)
        if moves is None:  # not a place at a time: a scattered weight is copied
            scattered = None
        words, slot = scattered or step.words(self.device, self._kept)
        if len(words) > MAX_ARGS:
            self._through(op, x, y, "takes too many arrays")
            return
        plain, tune = getattr(step.fn, "plain", None), self._tune
        if hasattr(step.fn, "line") and (plain or tune):
            # A line kernel of the CPU, and what stands in, if anything does.
            fn, plain = (
                f and ctypes.cast(f, ctypes.c_void_p) for f in (step.fn.line, plain)
            )
            self.call(fn, words, slot, x, y, keep=step, plain=plain)
            self.steps[-1].tune = tune and ctypes.cast(tune, ctypes.c_void_p)
            self._apart(step, moves or _moves(step, words, slot), bool(scattered))
            return
        alone = (x, y) == (INPUT, OUTPUT) and self.pool.dtype == torch.complex64
        if lines is not None and not scattered:
            # A generated kernel of a card: the loop starts it as Python does.
            self.call(ctypes.addressof(lines), words, slot, x, y, keep=step)
            self.steps[-1].kind = LINES
            if alone:
                self.ends = Ends()
            return
        if not isinstance(step.fn, ctypes._CFuncPtr):
            # A kernel behind a Python wrapper has no address to call from the loop.
            self._through(op, x, y, "is called through Python")
            if alone and getattr(step.fn, "fused", False):
                self.ends = Ends()
            return
        self.call(ctypes.cast(step.fn, ctypes.c_void_p), words, slot, x, y, keep=step)
        if scattered:  # read as if it lay in order: brought into it a place at a time
            self._apart(step, moves, True)

    def _apart(self, step, moves: list[int] | None, scattered: bool) -> None:
        """Has the kernel just added run a place at a time, where it can."""
        if moves is None:
            return
        shape = step.op.ishape
        last = self.steps[-1]
        last.moves = (ctypes.c_int64 * len(moves))(*moves)
        last.shape = (ctypes.c_int64 * len(shape))(*shape)
        last.rank = len(shape)
        if scattered:
            last.gather = ctypes.pointer(_gather(step))

    def call(
        self, fn, words: list[int], slot: int, x: int, y: int, keep=None, plain=None
    ) -> None:
        """A function called as compiled kernels are: ``words``, of which the
        first two and the two at ``slot`` are filled in with ``x`` and ``y``.
        ``plain`` runs where ``fn`` answers that it does not take the product."""
        packed = (ctypes.c_int64 * len(words))(*words)
        self._kept += [packed, fn, keep]
        self.steps.append(
            Step(fn, packed, (0.0,), 0, KERNEL, len(words), slot, x, y, 0, plain)
        )

    def clear(self, x: int, y: int, shape) -> None:
        """Zeros in ``y``; ``x`` is any array of finite numbers."""
        self._combine(SCALE, 0.0, x, y, shape)

    def host(self, run: Callable, x: int, y: int, why: str, op) -> None:
        """``run(given, out)`` between arrays laid out as those of ``op``."""
        self.direct.add(len(self.steps))
        self._host(run, x, y, why, op)

    def _through(self, op: LinearOperator, x: int, y: int, why: str) -> None:
        """A kernel the host starts, writing where the loop wants its result:
        no array of its own, and no copy."""
        self.direct.add(len(self.steps))
        self._host(lambda v, out: _apply._run(op, v, out), x, y, f"{op!r} {why}", op)

    def _host(self, call: Callable, x: int, y: int, why: str, op=None) -> None:
        self.why.append(why)
        # The arrays are the loop's or the last kernel's, with their axes.
        shapes = None if op is None else (op.ishape, op.oshape)
        self.calls[len(self.steps)] = (call, shapes)
        self.steps.append(Step(None, None, (0.0,), 0, HOST, 0, 0, x, y, 0))

    # --- running ----------------------------------------------------------------

    @property
    def native(self) -> bool:
        """Whether the loop runs without coming back to Python."""
        return not self.calls

    def rebind(self, old: torch.Tensor, new: torch.Tensor) -> None:
        """Use the array ``new`` where a kernel uses ``old``, of the same shape
        and strides, from the next run on."""
        if (old.shape, old.stride(), old.dtype) != (new.shape, new.stride(), new.dtype):
            raise ValueError(
                "an array can only be replaced by one laid out the same way"
            )
        was, now = old.data_ptr(), new.data_ptr()
        for step in self.steps:
            for i in range(step.count):
                if step.args[i] == was:
                    step.args[i] = now
        self._kept.append(new)

    def struct(self) -> _Program:
        """The C view, valid as long as this object is.  Made once all the
        programs of the pool are."""
        calls, direct, pool = self.calls, self.direct, self.pool
        ends = self.ends if len(self.steps) == 1 else None

        size = pool.dtype.itemsize
        begins = {i: [b // size for b in self.steps[i].begin] for i in calls}

        # Not a method: a callback that refers to its owner is a cycle, and the
        # arrays of the solve would wait for Python's garbage collector.
        def host(_context, step: int, x: int, y: int) -> int:
            def call() -> None:
                run, shapes = calls[step]
                given, to = pool.at(x), pool.at(y)
                if shapes is not None:
                    given, to = (
                        a.view(-1)[at : at + math.prod(s)].view(s)
                        for a, at, s in zip(
                            (given, to), begins[step], shapes, strict=True
                        )
                    )
                give = (to,) if step in direct else ()
                with lines_ends(ends):
                    out = run(given, *give)
                if out is not to:
                    to.copy_(out)

            return pool.guard(call)

        self._steps = (Step * len(self.steps))(*self.steps)
        self._callback = _HOST(host)
        return _Program(
            self._steps,
            pool.pointers(),
            self._callback,
            None,
            len(self.steps),
            None if ends is None else ctypes.pointer(ends),
        )


# --- proximal steps -------------------------------------------------------------------


class Layout(ctypes.Structure):
    _fields_ = [
        ("kept", ctypes.c_int64 * 2),
        ("kept_stride", ctypes.c_int64 * 2),
        ("joint", ctypes.c_int64 * 2),
        ("joint_stride", ctypes.c_int64 * 2),
    ]


def layout(shape: Sequence[int], joint: Sequence[int]) -> Layout | None:
    """How to walk a contiguous array of ``shape`` in groups of the entries
    along the axes ``joint``; None when that takes more than two loops each.  Not to
    be written into: it is made once."""
    return _layout_of(tuple(shape), tuple(joint))


@functools.lru_cache(256)
def _layout_of(shape: tuple[int, ...], joint: tuple[int, ...]) -> Layout | None:
    joint = {a % len(shape) for a in joint}
    runs: list[list[int]] = []  # [joint or not, size, stride], innermost first
    stride = 1
    for a in reversed(range(len(shape))):
        if shape[a] != 1:
            if runs and runs[-1][0] == (a in joint):
                runs[-1][1] *= shape[a]
            else:
                runs.append([a in joint, shape[a], stride])
        stride *= shape[a]
    out = Layout()
    for name, which in (("kept", False), ("joint", True)):
        found = [r[1:] for r in runs if r[0] == which][::-1]
        if len(found) > 2:
            return None
        found = [[1, 0]] * (2 - len(found)) + found
        for i, (size, step) in enumerate(found):
            getattr(out, name)[i] = size
            getattr(out, name + "_stride")[i] = step
    return out


def shrink(x: torch.Tensor, t: float, joint: Sequence[int]) -> bool:
    """Shrink ``x`` in place as the solvers do, on a processor: PyTorch takes
    the norm along an outer axis one entry at a time.  False: not done."""
    wide = x.dtype is torch.complex128
    if x.device.type != "cpu" or not (wide or x.dtype is torch.complex64):
        return False
    wrapped = torch._C._functorch.is_functorch_wrapped_tensor(x)
    if wrapped or x.is_conj() or not x.is_contiguous():
        return False
    lib, how = _runtime.solver_library("cpu", wide), layout(x.shape, joint)
    if lib is None or how is None:
        return False
    if x.numel():
        at, threads = x.data_ptr(), torch.get_num_threads()
        lib.mrlang_cpu_shrink(at, ctypes.byref(how), float(t), threads)
        torch.autograd.graph.increment_version(x)
    return True


class Prox(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("weight", ctypes.c_double),
        ("size", ctypes.c_int64),
        ("layout", Layout),
        ("function", ctypes.c_void_p),
        ("table", ctypes.POINTER(ctypes.c_int64)),
        ("shape", ctypes.c_int64 * MAX_RANK),
        ("whole", ctypes.c_int64 * MAX_RANK),
        ("steps", ctypes.c_void_p),
        ("back", ctypes.c_void_p),
        ("count", ctypes.c_int64),
        ("filters", ctypes.POINTER(ctypes.c_float)),
        ("taps", ctypes.c_int32),
        ("modes", ctypes.c_int32 * 2),
        ("shifts", ctypes.POINTER(ctypes.c_int64)),
        ("shift_count", ctypes.c_int64),
        ("coefficients", ctypes.c_int64),
        ("point", ctypes.c_void_p),
        ("each", ctypes.c_void_p),
        ("begin", ctypes.c_int64),
        ("levels", ctypes.c_void_p),
        ("derivative", ctypes.c_void_p),
        ("ahead", ctypes.c_int64),
        ("high", ctypes.c_double),
    ]


(
    PROX_HOST,
    PROX_SOFT,
    PROX_SCALE,
    PROX_CLAMP,
    PROX_LOW_RANK,
    PROX_WAVELET,
    PROX_TANGENT,
    PROX_ABOVE,
    PROX_LIST,
    PROX_AVERAGE,
    PROX_NORMALIZED,
    PROX_BALL,
    PROX_BOX,
) = range(13)


def pieces(prior, shape) -> list[tuple[int, tuple[int, ...], object]] | None:
    """A prior made of others as a list of steps: the first entry, the shape
    and the prior of each.  None for one that is not."""
    from . import priors as P

    shape = tuple(shape)
    if type(prior) is P.TotalGeneralizedVariation:  # of a split
        prior = prior._parts(shape)
    alone = type(prior) is P.Average and len(prior.priors) == 1
    if type(prior) is P.Successive or alone:
        found = [(0, shape, p) for p in prior.priors]
    elif type(prior) is P.Parts and sum(n for n, _ in prior.parts) == shape[0]:
        found, at, each = [], 0, math.prod(shape[1:])
        for n, p in prior.parts:
            if p is not None:
                found.append((at * each, (n, *shape[1:]), p))
            at += n
    else:
        return None
    flat = []
    for at, part, p in found:
        for more, inside, q in pieces(p, part) or [(0, part, p)]:
            flat.append((at + more, inside, q))
    return flat


class ProxStep:
    """The proximal step of ``prior``, a prior or a function ``prox(v, step)``,
    on arrays of ``shape``.  The library's own priors run in C++; anything
    else, a subclass of them included, is called back.

    ``turns`` applications are planned for, the first of which may be left out
    (``skip``).  ``coefficients`` is an array of the pool for those of a
    wavelet prior (``coefficients(prior, shape)`` says how large).
    """

    def __init__(
        self, prior, shape, pool: Pool, turns=1, skip=False, coefficients=-1
    ) -> None:
        from . import priors as P

        self.prior, self.shape, self.kind = prior, tuple(shape), pool.device.type
        self.call = getattr(prior, "prox", prior)
        self.why = "" if hasattr(prior, "prox") else "a function"
        #: Whether it is called with what is in host memory as it is.
        self.from_host = bool(getattr(prior, "from_host", False))
        self.steps, self.each, self._draw = [], (), None
        self.shifts = None
        self.c = c = Prox()
        c.size = math.prod(self.shape)
        c.rank = len(self.shape)
        if c.rank <= MAX_RANK:
            c.shape[: c.rank] = self.shape
        kind = type(prior)
        if kind in (P.L1, P.TotalVariation):
            joint = prior.joint_axes if kind is P.L1 else prior._joint(c.rank)
            self._soft(PROX_SOFT, joint)
        elif kind is P.Tangent:
            self._soft(PROX_TANGENT, prior.joint_axes)
            c.point = prior.point.data_ptr()
        elif kind is P.Slope:
            self._slope(pool, turns, skip, coefficients)
            return
        elif kind is P.L2:
            c.kind = PROX_SCALE
        elif kind is P.NonNegative:
            c.kind = PROX_CLAMP
        elif kind is P.RealAbove:
            c.kind, c.weight = PROX_ABOVE, prior.minimum
            return
        elif kind is P.Box and _number(prior.low) and _number(prior.high):
            c.kind, c.weight, c.high = PROX_BOX, float(prior.low), float(prior.high)
            return
        elif kind is P.Ball and _number(prior.radius) and float(prior.radius) > 0:
            self._soft(PROX_BALL, prior.joint_axes)
            c.weight = float(prior.radius)
            return
        elif found := pieces(prior, self.shape):
            self._list(found, pool, turns, skip, coefficients)
            return
        elif kind is P.Normalized:
            self._normalized(pool, turns, skip, coefficients)
            return
        elif kind is P.Average:
            each = [(0, self.shape, p) for p in prior.priors]
            self._list(each, pool, turns, skip, coefficients, PROX_AVERAGE)
            return
        elif kind in P.STEPS and pool.dtype != torch.complex64:
            self.why = "its module computes in single precision"
        elif kind in (P.LocallyLowRank, P.LocallySparse):
            self._on_blocks(turns, skip, coefficients)
        elif kind is P.Wavelet:
            self._wavelet(turns, skip, coefficients)
        elif not self.why:
            self.why = "its proximal step is Python code"
        if c.kind != PROX_HOST:
            c.weight = plain(getattr(prior, "weight", 0.0)) * (c.weight or 1.0)

    @property
    def native(self) -> bool:
        return self.c.kind != PROX_HOST

    def _list(self, found, pool, turns, skip, room, kind=PROX_LIST) -> None:
        """Steps of their own, all in C++ or none of them."""
        steps = [
            ProxStep(
                p, shape, pool, turns, skip, room if coefficients(p, shape) else -1
            )
            for _, shape, p in found
        ]
        self.why = "; ".join(dict.fromkeys(s.why for s in steps if s.why))
        if self.why:
            return
        self.steps = steps  # what their structures point to
        self.each = (Prox * len(steps))(*(s.c for s in steps))
        for c, (at, _, _) in zip(self.each, found, strict=True):
            c.begin = at
        self.c.kind, self.c.count = kind, len(steps)
        self.c.each = ctypes.addressof(self.each)
        self.c.coefficients = room

    def _normalized(self, pool, turns, skip, room) -> None:
        prior, c = self.prior, self.c
        of = ProxStep(prior.prior, self.shape, pool, turns, skip, room)
        found, self.why = layout(self.shape, prior.axes), of.why
        if found is None:
            self.why = "along axes that lie apart"
        if self.why:
            return
        c.kind, c.layout, c.coefficients, c.count = PROX_NORMALIZED, found, room, 1
        self.steps, self.each = [of], (Prox * 1)(of.c)
        c.each = ctypes.addressof(self.each)
        n = math.prod(found.kept)
        if prior._held is None:
            self.norms = torch.empty(n, dtype=torch.float64, device=pool.device)
        else:
            self.norms = prior._held.double().reshape(-1)
            c.ahead = 1
        c.point = self.norms.data_ptr()

    def _slope(self, pool, turns, skip, room) -> None:
        """The step that the prior differentiates, at a point, with its own shifts."""
        prior = self.prior
        of = ProxStep(prior.prior, self.shape, pool, turns, skip, room)
        self.why = of.why
        if not of.why and prior.room(self.shape) is None:
            self.why = "its derivative is not compiled for this size"
        if not self.why:
            self.steps, self.c = [of], of.c  # which refers to what `of` has made
            self.c.point = prior.point.data_ptr()
            self.c.ahead = prior.ahead
            self.c.coefficients = room

    def _soft(self, kind: int, joint, shape=None) -> None:
        found = layout(shape or self.shape, joint)
        if found is None:
            self.why = "its joint axes alternate with the others too often"
        else:
            self.c.kind, self.c.layout = kind, found

    def _draws(self, turns: int, skip: bool, draw: Callable[[], list[int]]) -> None:
        """The random shifts of every application, drawn ahead."""
        axes = [a % self.c.rank for a in self.prior.axes]
        table = (ctypes.c_int64 * (turns * self.c.rank))()
        for i in range(int(skip), turns):
            for a, s in zip(axes, draw(), strict=True):
                table[i * self.c.rank + a] = s
        self.c.shifts, self.c.shift_count, self._draw = table, turns, draw
        self.shifts = table  # who keeps it past the next draw needs the array itself

    def shuffle(self, turns: int, given=None) -> None:
        """Draws the random shifts of the next ``turns`` applications, or takes those
        that another step had."""
        if given is not None:
            self.c.shifts, self.c.shift_count = given, turns
            return
        if self._draw is not None:
            self._draws(turns, False, self._draw)
        for step, c in zip(self.steps, self.each, strict=True):
            step.shuffle(turns)
            if step._draw is not None:
                c.shifts, c.shift_count = step.c.shifts, step.c.shift_count

    def _on_blocks(self, turns: int, skip: bool, room: int) -> None:
        from . import priors as P

        prior, c = self.prior, self.c
        kind, low = self.kind, type(prior) is P.LocallyLowRank
        block, _, weight = prior._grid(self.shape)
        table = prior._table(self.shape, kind)
        if table is None or c.rank > MAX_RANK:
            what = "shrinkage" if low else "transform"
            self.why = f"its blocks are too large for the compiled {what}"
            return
        lib = (low_rank_library if low else block_transform_library)(kind)
        name = f"mrlang_{kind}_" + ("low_rank" if low else "block_transform")
        # Both modules take the table of runtime/blocks.h and have one signature.
        c.kind = PROX_LOW_RANK
        c.function = ctypes.cast(getattr(lib, name), ctypes.c_void_p)
        c.derivative = ctypes.cast(getattr(lib, name + "_derivative"), ctypes.c_void_p)
        c.table = table
        c.weight = plain(weight / prior.weight) if prior.weight else 1.0
        c.coefficients = -1 if prior._window() is None else room
        if prior.randshift and not prior.overlapping:
            draw = functools.partial(prior._shifts, block, self.shape)
            self._draws(turns, skip, lambda: [-s for s in draw()])

    def _wavelet(self, turns: int, skip: bool, coefficients: int) -> None:
        prior, c = self.prior, self.c
        lib = wavelet_library(self.kind)
        W = prior.wavelet(self.shape)
        if c.rank > MAX_RANK or lib is None:
            self.why = "it has too many axes" if lib else "its module is not built"
            return
        self._soft(PROX_WAVELET, prior.joint_axes, W.oshape)
        if c.kind == PROX_HOST:
            return
        fn = getattr(lib, f"mrlang_{self.kind}_wavelet")
        c.function = ctypes.cast(fn, ctypes.c_void_p)
        if self.kind == "cuda":
            c.levels = ctypes.cast(lib.mrlang_cuda_wavelet_levels, ctypes.c_void_p)
        c.shape[: c.rank], c.whole[: c.rank] = self.shape, W.oshape
        c.steps, c.back, c.count = (
            *map(ctypes.addressof, (W.steps, W.back)),
            len(W.steps),
        )
        c.filters, c.taps, c.modes[:] = W.filters, W.taps, W.modes
        c.coefficients = coefficients
        if prior.randshift:
            self._draws(turns, skip, lambda: prior._shifts(W))

    def struct(self) -> Prox:
        return self.c


_PROX = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double
)
_MONITOR = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
)


_TUNE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_double
)


#: ``Called`` in runtime/common/ops.h.
CALLED = ctypes.CFUNCTYPE(
    *(ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32),
    ctypes.c_double,
)


class Hooks(ctypes.Structure):
    _fields_ = [
        ("prox", _PROX),
        ("monitor", _MONITOR),
        ("context", ctypes.c_void_p),
        ("tune", _TUNE),
    ]


#: A prior, and an image near the result of its next proximal step.
_NEAR: contextvars.ContextVar = contextvars.ContextVar("near", default=(None, None))


@contextlib.contextmanager
def starting(prior, near: torch.Tensor | None):
    """Around the proximal step of ``prior``: ADMM's image, which the result comes ever
    closer to, for those that iterate themselves."""
    token = _NEAR.set((prior, near))
    try:
        yield
    finally:
        _NEAR.reset(token)


def nearby(prior, v: torch.Tensor) -> torch.Tensor | None:
    """Where the proximal step of ``prior`` at ``v`` may start, if not there."""
    of, near = _NEAR.get()
    same = of is prior and near is not None and near.shape == v.shape
    return near if same and near.device == v.device and near.dtype == v.dtype else None


def called(prior, z: torch.Tensor, step: float, near=None, at=None) -> None:
    """``z`` becomes the proximal step of ``prior`` at it, or at its copy ``at``.
    ``near``: see ``starting``."""
    with starting(prior, near):
        out = getattr(prior, "prox", prior)(z if at is None else at, step)
    if out is not z:
        z.copy_(out)


def _hooks(
    pool: Pool,
    steps: Sequence[ProxStep],
    monitor: Callable | None,
    precond=None,
    near: Sequence[bool] = (),
) -> Hooks:
    """``near``: by the step, whether its result is near the image, in buffer 0."""

    def prox(_context, index: int, buffer: int, step: float) -> int:
        def call() -> None:
            z, prior = pool.buffers[buffer], steps[index]
            with pool.lend():
                at = z
                if z.device != pool.device:
                    if prior.from_host:
                        _settle(pool.device)
                    else:
                        at = z.to(pool.device)
                x = pool.at(0) if near and near[index] else None
                called(prior.prior, z, step, x, at)

        return pool.guard(call)

    def watch(_context, i: int, buffer: int) -> int:
        def call() -> None:
            x = pool.buffers[buffer]
            if x.device != pool.device:
                torch.cuda.current_stream(pool.device).synchronize()
            monitor(i, x)

        return pool.guard(call)

    def tune(_context, rho: float, lam: float) -> int:
        return pool.guard(lambda: precond.set(rho, lam))

    return Hooks(
        _PROX(prox),
        _MONITOR(watch) if monitor else _MONITOR(),
        None,
        _TUNE(tune) if precond is not None else _TUNE(),
    )


# --- the solvers ----------------------------------------------------------------


MAX_DIFFERENCES = 4


class Grid(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_int64),
        ("size", ctypes.c_int64 * MAX_DIFFERENCES),
        ("stride", ctypes.c_int64 * MAX_DIFFERENCES),
        ("times", ctypes.c_double * MAX_DIFFERENCES),
        ("scale", ctypes.c_double * MAX_DIFFERENCES),
        ("pairs", ctypes.c_int64),
    ]


def grid(shape: Sequence[int], *G) -> Grid | None:
    """The finite differences ``G`` of a contiguous array of ``shape`` for the
    solver's own passes; None if it has none for them.  Of several, only their
    ``G^H G`` together."""
    axes = [a for g in G for a in g.axes]
    scales = [s for g in G for s in g.scales]
    kept = sorted(set(axes))
    if len(kept) > MAX_DIFFERENCES or math.prod(shape) >= 1 << 32:
        return None
    out = Grid(len(kept))
    for i, a in enumerate(kept):
        out.size[i], out.stride[i] = shape[a], math.prod(shape[a + 1 :])
        own = [s for b, s in zip(axes, scales, strict=True) if b == a]
        out.times[i], out.scale[i] = sum(s * s for s in own), own[0]
    return out


def differences(shape, G) -> tuple[Grid | None, list]:
    """The finite differences among the transforms ``G`` as one grid, and the
    ``G_j.N`` of the others."""
    near = [g for g in G if type(g) in (Gradient, Strained)]
    near_grid = grid(shape, *near) if near else None
    skipped = near if near_grid is not None else []
    rest = [g.N for g in G if g is not None and not any(g is s for s in skipped)]
    return near_grid, rest


_FILL = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int64)


class Parts(ctypes.Structure):
    """Mirrors ``Parts`` in runtime/parts.h."""


class System(ctypes.Structure):
    _fields_ = [
        ("normal", ctypes.POINTER(_Program)),
        ("terms", ctypes.POINTER(_Program)),
        ("count", ctypes.c_int64),
        ("rho", ctypes.c_double),
        ("lam", ctypes.c_double),
        ("t", ctypes.c_int32),
        ("z", ctypes.c_int32),
        ("inverse", ctypes.POINTER(_Program)),
        ("grid", ctypes.POINTER(Grid)),
        ("parts", ctypes.POINTER(Parts)),
        ("noise", ctypes.c_double),
    ]


Parts._fields_ = [
    ("system", ctypes.POINTER(System)),
    *[(n, ctypes.c_int64) for n in ("count", "size")],
    *[(n, ctypes.c_int64 * 4) for n in ("shape", "stride")],
    *[(n, ctypes.c_void_p) for n in ("maps", "room")],
    *[(n, ctypes.c_int64 * 4) for n in ("maps_shape", "maps_stride")],
    ("fill", _FILL),
    ("context", ctypes.c_void_p),
]


class Apart:
    """The linear solve of ``pool``'s arrays x and r for a few places of the
    image at a time, as ``_places.Places`` has found them (runtime/parts.h)."""

    @property
    def native(self) -> bool:
        return self.program.native

    def __init__(self, places, pool: Pool) -> None:
        self.places = places
        own = places.vectors()
        self.pool = Pool(own)
        self.pool.guard = pool.guard  # who runs the loop hears of an error
        self._each = None
        if hasattr(places, "turn"):  # every part has an operator of its own
            from ._items import Turns  # which makes them of ``Program``

            self._each = Turns(places, self.pool)
            self.program, self._normal = self._each.program, self._each.first
        else:
            self.program = Program(places.normal, self.pool)
            self._normal = self.program.struct()
        self._system = System(ctypes.pointer(self._normal))
        self._system.t = self._system.z = -1
        if places.terms:
            self._grid = grid(places.like.shape, *places.terms)
            self._system.grid = ctypes.pointer(self._grid)
        # Neither refers to this object, which would be a cycle.
        each, system = self._each, self._system
        if each is not None:
            each.start(system)
        turn = None if each is None else lambda first: each.turn(system, first)
        self.parts = parts_of(places, pool, turn)
        self.parts.system = ctypes.pointer(system)


def parts_of(places, pool: Pool, turn: Callable | None = None) -> Parts:
    """How the image, and the coil maps if there are any, lie apart; ``turn``: what
    else to do when the places from ``first`` on have their turn."""
    flat, room, c = places.flat, places.maps, Parts()
    stride = torch.empty(flat.shape, device="meta").stride()
    c.count, c.size = places.count, places.size
    ones = 4 - len(flat.order)
    size = (places.size, *flat.image[1:])
    # The places first, then ones, then what is left of the image.
    c.shape[:] = (size[0], *(1,) * ones, *size[1:])
    far = [stride[a] for a in flat.order]
    c.stride[:] = (far[0], *(0,) * ones, *far[1:])
    plain = room is not None and places.phase is None and flat.kernels is None
    # C++ copies single precision, and leaves maps in another to PyTorch.
    single = plain and not flat.pairs and flat.maps.dtype == torch.complex64
    if single and flat.maps.device == room.device:
        maps = flat.maps
        maps = maps if maps.dim() == 4 else maps.select(2, 0)
        c.maps, c.room = maps.data_ptr(), room.data_ptr()
        c.maps_shape[:] = (maps.shape[0], places.size, *maps.shape[2:])
        c.maps_stride[:] = maps.stride()
        return c
    fill, phase = flat.fill, places.phase
    go = turn or (lambda first: fill(room, first, phase))
    c.fill = _FILL(lambda _context, first: pool.guard(lambda: go(first)))
    return c


class Fista(ctypes.Structure):
    _fields_ = [
        ("normal", ctypes.POINTER(_Program)),
        ("prior", ctypes.POINTER(Prox)),
        ("hooks", Hooks),
        *[(n, ctypes.c_int64) for n in ("n", "iters", "check")],
        ("steps", ctypes.POINTER(ctypes.c_double)),
        ("shrinks", ctypes.POINTER(ctypes.c_double)),
        *[(n, ctypes.c_double) for n in ("p", "q", "r", "tol")],
        *[(n, ctypes.c_int32) for n in ("started", "result", "optimized", "restart")],
    ]


EACH_CG, EACH_FISTA, EACH_ADMM, EACH_PARTS, EACH_LARGEST = range(5)


class Each(ctypes.Structure):
    """Mirrors ``Each`` in runtime/parts.h."""

    _fields_ = [
        ("parts", Parts),
        ("run", ctypes.c_void_p),
        *[(n, ctypes.c_int32) for n in ("kind", "started")],
        *[(n, ctypes.c_void_p) for n in ("b", "x")],
        *[(n, ctypes.c_int64) for n in ("images", "n")],
        ("tol", ctypes.c_double),
        *[(n, ctypes.c_int64) for n in ("iters", "check")],
    ]


class Split(ctypes.Structure):
    _fields_ = [
        ("forward", ctypes.POINTER(_Program)),
        ("adjoint", ctypes.POINTER(_Program)),
        ("prox", ctypes.POINTER(Prox)),
        ("size", ctypes.c_int64),
        *[(n, ctypes.c_int32) for n in ("z", "u", "v", "behind")],
        ("grid", ctypes.POINTER(Grid)),
        *[(n, ctypes.c_int32) for n in ("kept", "field")],
        ("each", ctypes.c_int64),
        ("second", ctypes.POINTER(Prox)),
        *[(n, ctypes.c_int32) for n in ("half", "pairs")],
    ]


class Admm(ctypes.Structure):
    _fields_ = [
        ("system", System),
        ("splits", ctypes.POINTER(Split)),
        ("hooks", Hooks),
        *[(n, ctypes.c_int64) for n in ("count", "n", "iters")],
        ("rhos", ctypes.POINTER(ctypes.c_double)),
        ("rho_count", ctypes.c_int64),
        ("alpha", ctypes.c_double),
        ("cg_tol", ctypes.c_double),
        ("cg_drop", ctypes.c_double),
        ("cg_iters", ctypes.c_int64),
        *[(n, ctypes.c_double) for n in ("abstol", "reltol", "mu", "tau_max")],
        *[(n, ctypes.c_int32) for n in ("b", "t", "hz", "hu", "fresh")],
        *[(n, ctypes.c_int32) for n in ("started", "residuals", "dynamic_rho")],
        *[(n, ctypes.c_int32) for n in ("dynamic_tau", "relative_norm", "hogwild")],
        *[(n, ctypes.c_int32) for n in ("image_only", "apart", "padding")],
        ("rho", ctypes.c_double),
        ("cg_done", ctypes.c_int64),
    ]


def library(like: torch.Tensor, device: torch.device | None = None):
    """The C++ solvers for data like this, on its device or another, or None."""
    if like.dtype not in (torch.complex64, torch.complex128):
        return None
    device = like.device if device is None else device
    return solver_library(device.type, like.dtype == torch.complex128)


def _run(name: str, pool: Pool, struct, *args):
    """A solver, whose arguments start with a structure."""
    return _launch(name, pool, ctypes.byref(struct), *args)


def _launch(name: str, pool: Pool, *args):
    """Call a solver on the arrays of ``pool``."""
    kind = pool.device.type
    lib = solver_library(kind, pool.dtype == torch.complex128)
    if kind == "cpu":
        return pool.finish(
            getattr(lib, f"mrlang_cpu_{name}")(*args, torch.get_num_threads())
        )
    with torch.cuda.device(pool.device):
        runtime("cuda").mrlang_cuda_clear_error()
        room = lib.mrlang_cuda_solver_scalars()
        scalars = torch.empty(room, dtype=torch.float64, device=pool.device)
        stream = torch.cuda.current_stream().cuda_stream
        fn = getattr(lib, f"mrlang_cuda_{name}")
        return pool.finish(fn(*args, scalars.data_ptr(), stream))


class Solves(NamedTuple):
    """Solves inside others: how many, their steps together, the most of one, and how
    many ended at the limit of their steps before they met their tolerance."""

    count: int
    steps: int
    most: int
    open: int


def solves(like: torch.Tensor) -> tuple[Solves, Solves]:
    """Of linear systems and of smooth energies, on the device and in the precision of
    ``like``, since the last time this was asked.  Taken apart, each part counts."""
    lib, kind, out = library(like), like.device.type, (ctypes.c_int64 * 8)()
    getattr(lib, f"mrlang_{kind}_solves")(out)
    return Solves(*out[:4]), Solves(*out[4:])


class _Mixing(ctypes.Structure):
    """``Mixing`` in runtime/common/ops.h."""

    MOST = 32
    _fields_ = [
        ("room", ctypes.c_int32),
        ("count", ctypes.c_int32),
        ("size", ctypes.c_void_p),
        ("images", ctypes.c_void_p),
        ("residuals", ctypes.c_void_p),
        ("turn", ctypes.c_int64),
        ("far", ctypes.c_double),
        ("whole", ctypes.c_double),
        ("gram", ctypes.c_double * MOST**2),
    ]


class Mixing:
    """Anderson acceleration of arrays like ``like`` (``mix`` in runtime/layers.h): the
    last ``room`` images and what they were off by, in page-locked host memory where
    they are large and the arrays on a card."""

    def __init__(self, room: int, like: Sequence[torch.Tensor]) -> None:
        self.device, self.dtype = like[0].device, like[0].dtype
        self.held = [
            [_stream.beside(t) for _ in range(room) for t in like] for _ in range(2)
        ]
        self._sizes = (ctypes.c_int64 * len(like))(*(t.numel() for t in like))
        self._rows = [_addresses(row) for row in self.held]
        self.struct = _Mixing(
            room, len(like), *map(ctypes.addressof, (self._sizes, *self._rows))
        )
        self.address = ctypes.addressof(self.struct)

    def __call__(self, now, before, tol: float) -> bool:
        """Whether they moved by less than ``tol`` of their norm; if not, the next turn
        starts from ``before``."""
        pool = Pool([*now, *before], self.device)
        there = _addresses(now), _addresses(before)
        return _launch("mix", pool, self.address, *there, tol) == 1

    @property
    def off(self) -> float:
        """What the last turn was off by, of the arrays' norm."""
        far, whole = self.struct.far, self.struct.whole
        return math.sqrt(far / whole) if whole > 0 else 0.0

    def close(self) -> None:
        """The card has read all of it."""
        _settle(self.device)


def _addresses(arrays: Sequence[torch.Tensor]):
    return (ctypes.c_void_p * len(arrays))(*(t.data_ptr() for t in arrays))


def _doubles(values: Sequence[float]):
    return (ctypes.c_double * len(values))(*values)


def _program(normal, pool: Pool):
    """The program of an operator, or of what ``_each`` runs in its place."""
    make = getattr(normal, "program_in", None)
    return Program(normal, pool) if make is None else make(pool)


def _start(b: torch.Tensor, x0: torch.Tensor | None) -> torch.Tensor:
    x = torch.zeros(b.shape, dtype=b.dtype, device=b.device)
    return x if x0 is None else x.copy_(x0)


def home(x: torch.Tensor, device) -> torch.Tensor:
    """``x`` where the caller's arrays are.  From a card into page-locked memory,
    which PyTorch keeps for the next: pages the process has not touched yet
    take longer than the crossing."""
    if x.device.type != "cuda" or torch.device(device).type != "cpu":
        return x.to(device)
    return torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x)


def _room(like: torch.Tensor, device, shape=None, apart=False) -> torch.Tensor:
    """An array of a solve on ``device``, or ``apart`` from it: in page-locked
    host memory, which the passes of a card read and write where it is."""
    shape = like.shape if shape is None else shape
    if apart and device.type == "cuda":
        return torch.empty(shape, dtype=like.dtype, pin_memory=True)
    return torch.empty(shape, dtype=like.dtype, device=device)


def _settle(device: torch.device) -> None:
    """Before the host reads what the card wrote into its memory, or uses that
    memory for something else."""
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()


def cg(
    normal,
    b,
    lam,
    x0,
    iters,
    tol,
    check,
    precond=None,
    device=None,
    apart=0,
    launch=_run,
    noise=0.0,
) -> torch.Tensor:
    """See ``_solvers.cg``.  Holds x, r, p and q; a preconditioner writes
    into q, which nobody reads between two products.

    ``apart`` of them, x and then r, are kept in page-locked host memory,
    which the passes of a card read and write where it is.  An operator never
    sees these two: x is touched once an iteration and r three times, always
    front to back.  bartorch has all four on one side (``CG(device=)``,
    src/bartorch/optim/_linear.py; mri2qmap-bartorch's ``--cg host``)."""
    device = b.device if device is None else device

    x, r, p, q = (_room(b, device, apart=i < apart) for i in range(4))
    r.copy_(b.detach())
    x = x.zero_() if x0 is None else x.copy_(x0)
    pool = Pool([x, r, p, q], device)
    started = 0 if x0 is None else APART if apart else 1
    program = _program(normal, pool)
    z, inverse = -1, None
    if precond is not None:
        precond.set(0.0, lam)
        z, inverse = CG_Q, Program(precond.op, pool)
    c = program.struct()
    system = System(ctypes.pointer(c), None, 0, 0.0, lam, -1, z)
    system.noise = noise
    if inverse is not None:
        system.inverse = ctypes.pointer(inverse.struct())
    args = (x.numel(), started, tol, iters, max(check, 1))
    try:
        launch("cg", pool, system, *args)
    finally:
        if apart:
            _settle(device)
    return x


def noise(like: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Random numbers where ``like`` is, the same ones on every device."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(like.shape, dtype=torch.float32, generator=g, device="cpu")
    return r.to(like.device).to(like.dtype)


def lanczos(normal, r: torch.Tensor, iters: int, launch=None) -> float:
    """See ``_solvers.max_eig``.  Overwrites ``r``, but for a ``launch`` that runs
    other parts from it, whose result it is."""
    first = r if launch is None else torch.empty_like(r)
    x = r.new_empty(0) if launch is None else torch.zeros_like(r)
    pool = Pool([x, first, torch.empty_like(r), torch.empty_like(r)])
    c = _program(normal, pool)
    s = c.struct()
    if launch is not None:
        system = System(ctypes.pointer(s), None, 0, 0.0, 0.0, -1, -1)
        return launch(pool, system, r, iters)
    return _launch("lanczos", pool, ctypes.byref(s), r.numel(), iters)


def fista(
    normal, b, prior, x0, steps, tol, check, pqr, monitor, launch=_run, restart=0
) -> tuple[torch.Tensor, int]:
    """See ``_solvers.fista``.  Holds x, z, and one block for the gradient or,
    in turn, the coefficients of a wavelet prior.  A prior that is called back
    has that block's memory meanwhile.  With "optimized" as ``pqr`` it is ``pogm``.
    ``restart``: see ``_solvers._fista``."""
    x = _start(b, x0)
    b = b.contiguous()
    pool = Pool([x, torch.empty_like(x), x, b])
    room = _shares(prior, pool, x)
    program = _program(normal, pool)
    started = x0 is not None
    turns = len(steps) + 1
    g = ProxStep(prior, b.shape, pool, turns, not started, room)
    c, hooks = program.struct(), _hooks(pool, [g], monitor)
    run = Fista(
        ctypes.pointer(c),
        ctypes.pointer(g.struct()),
        hooks,
        *(x.numel(), len(steps), max(check, 1)),
        *(_doubles([s[k] for s in steps]) for k in (0, 1)),
        *((0.0, 0.0, 0.0) if pqr == "optimized" else pqr),
        tol,
        *(int(started), 0, int(pqr == "optimized"), restart),
    )
    done = launch("fista", pool, run)
    return pool.buffers[run.result], done


def _shares(prior, pool: Pool, like: torch.Tensor) -> int:
    """Gives ``pool`` the array of fista's gradient, whose memory a prior has in
    turn: the number of its coefficients, or -1."""
    whole = coefficients(prior, like.shape)
    shared = like.new_empty(max(like.numel(), math.prod(whole or (0,))))
    pool.buffers[2] = shared[: like.numel()].view(like.shape)
    pool.spare = shared
    return pool.add(shared[: math.prod(whole)].view(whole)) if whole else -1


def coefficients(prior, shape) -> tuple[int, ...] | None:
    """The shape of the array a prior works in beside its argument: that of a
    wavelet prior's coefficients, or the working memory of low-rank blocks that
    overlap or of an average.  None for other priors."""
    from . import priors as P

    if type(prior) is P.LocallyLowRank:
        if prior._window() is None:
            return None
        table = prior._table(shape, "cpu")
        if table is None:
            return None
        # A card may turn down what a processor does with less memory.
        kinds = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        kinds = [k for k in kinds if low_rank_library(k) is not None]
        return (max(_priors._low_rank_room(k, table) for k in kinds),)
    if type(prior) is P.LocallySparse:
        room = prior._room(shape)
        return room and (room,)
    if type(prior) is P.Slope:
        return prior.room(shape) or None
    if type(prior) is P.Normalized:
        return coefficients(prior.prior, shape)
    several = pieces(prior, shape)
    average = several is None and type(prior) is P.Average
    if average:
        several = [(0, shape, p) for p in prior.priors]
    found = [coefficients(p, s) for _, s, p in several or ()]
    # One after the other in the same memory; see `average` in runtime/solvers.h.
    most = max((math.prod(f) for f in found if f), default=0)
    if average:
        return (min(len(several) - 1, 2) * math.prod(shape) + most,)
    if most:
        return (most,)
    return prior.wavelet(shape).oshape if type(prior) is P.Wavelet else None


def admm(
    normal,
    b,
    priors,
    G,
    rhos,
    iters,
    inner,
    x0,
    alpha,
    balance,
    hogwild,
    monitor,
    precond=None,
    image_only=False,
    device=None,
    apart=0,
    places=None,
    paired=False,
    launch=_run,
):
    """See ``_solvers.admm``.  Returns x, the scaled duals and the last rho.
    With ``image_only`` the priors are not applied after the last solve.  ``paired``:
    the image is real, two neighbours along its last axis an entry (``in_pairs``).

    Holds x and the residual of the linear system, z and u of every prior or
    their sum (``one_array``), and one block of memory for what is needed at
    different times: the other vectors of the linear solve; ``G x`` where the
    residuals are wanted; the coefficients of a wavelet prior; the shrinkage's
    factors of total variation.

    ``apart`` counts the arrays kept in page-locked host memory, in the order
    of ``movable``: the solver's passes use them there, and a prior that is
    called back gets its argument on the card.  Such a prior has the memory of
    that block while it runs.
    """
    from . import priors as P

    device = b.device if device is None else device
    away = set(movable(priors, G, balance, x0, precond, b)[0][:apart])
    n, own, started = b.numel(), isinstance(x0, list), x0 is not None
    x0 = x0.pop() if own else x0
    if own and x0.device == device and "x" not in away:
        x = x0.contiguous()  # nobody else holds it
    else:
        x = _room(b, device, apart="x" in away)
        x = x.copy_(x0) if started else x.zero_()
    x0 = None
    shapes = [tuple(b.shape) if g is None else tuple(g.oshape) for g in G]
    sizes = [math.prod(s) for s in shapes]
    single = [one_array(p, g, balance, x) for p, g in zip(priors, G, strict=True)]
    near, terms = differences(b.shape, G)
    # What only this loop's passes read has no program.
    programs = [
        g is not None and not (one and near) for g, one in zip(G, single, strict=True)
    ]
    wholes = [coefficients(p, s) for p, s in zip(priors, shapes, strict=True)]
    beside = [m for on, m in zip(programs, sizes, strict=True) if on]
    beside = beside if balance.wanted else []
    beside += [math.prod(w) for w in wholes if w]
    each, factors = [0] * len(G), [0]
    for j, (g, p) in enumerate(zip(G, priors, strict=True)):
        if g is not None and single[j]:  # see Shorter and Leaning in C++
            parts = [p]
            if type(g) is Strained:
                parts = [q for *_, q in pieces(p, g.oshape)]
            together = 0 in _joint(parts[0], len(g.oshape))
            each[j] = 0 if together else n
            real = type(parts[0]) is not P.Tangent and not paired
            size = (n + 1) // 2 if real else n
            factors.append(size * (len(parts) if together else len(g.axes)))
    # The right-hand side in q is formed with them.  A solve for a few ``places`` at
    # a time (``Apart``) has a p of its own, and q serves the stopping test alone.
    at = 0 if places is not None else max([n, *factors])  # of q
    linear = bool(terms) or any(programs)
    ends = at + n + (n if linear else 0)
    room = max([ends, *beside])
    room = torch.empty(room, dtype=b.dtype, device=device)

    def part(shape, at: int = 0) -> torch.Tensor:
        return room[at : at + math.prod(shape)].view(shape)

    r = _room(b, device, apart="r" in away)
    pool = Pool([x, r, part(b.shape), part(b.shape, at)], device)
    if b.device != device:  # read once an iteration, by a pass
        b = _room(b, device, apart=True).copy_(b)
    at_b = pool.add(b.contiguous())
    at_t = pool.add(part(b.shape, at + n)) if linear else -1
    at_z = CG_Q if precond is not None else -1
    hz = hu = fresh = -1
    if balance.wanted:
        hz, hu, fresh = pool.new(b.shape), pool.new(b.shape), 2
    N = _program(normal, pool) if places is None else None
    splits, steps, pairs, duals = [], [], [], []
    if not (balance.wanted and linear):  # or G x waits there for its residual
        pool.spare = room
    for j, (g, p) in enumerate(zip(G, priors, strict=True)):
        shape, size, whole = shapes[j], sizes[j], wholes[j]
        c = pool.add(part(whole)) if whole else -1
        field = type(g) is Strained
        halves = pieces(p, shape) if field else [(0, shape, p)]
        turns = iters + 1, not started
        steps.append([ProxStep(q, part, pool, *turns, c) for _, part, q in halves])
        pairs.append([Program(o, pool) for o in (g, g.H)] if programs[j] else None)
        half = halved(p, g, balance, x, image_only and iters <= ROUGH)
        there = ((size + 1) // 2,) if half else shape
        z = pool.add(_room(b, device, there, ("z", j) in away))
        if single[j]:
            splits.append(Split(None, None, None, size, z, -1, -1, 0))
            splits[-1].half, splits[-1].pairs = half, paired
            duals.append(z)
            if g is not None:
                own = grid(b.shape, g)
                own.pairs = paired
                splits[-1].grid = ctypes.pointer(own)
                splits[-1].kept, splits[-1].each = CG_P, each[j]
            if field:
                splits[-1].field = pool.new((len(g.axes), *b.shape))
            continue
        u = pool.add(_room(b, device, shape, ("u", j) in away))
        duals.append(u)
        # G x: apart where there is room, so that one pass does the rest.
        v = pool.add(part(shape)) if g is not None and size <= len(room) else -1
        splits.append(Split(None, None, None, size, z, u, v, 0))
    terms = [Program(t, pool) for t in terms]
    inverse = None if precond is None else Program(precond.op, pool)
    # Every array is known now: the C views can be made.
    kept, plainly = [], [g is None for g in G]
    for s, own, pair in zip(splits, steps, pairs, strict=True):
        s.prox = ctypes.pointer(own[0].struct())
        if len(own) > 1:
            s.second = ctypes.pointer(own[1].struct())
        if pair is not None:
            kept += [q.struct() for q in pair]
            s.forward, s.adjoint = map(ctypes.pointer, kept[-2:])
    c = _Program(None, pool.pointers()) if N is None else N.struct()
    images = (_Program * len(terms))(*[t.struct() for t in terms])
    if inverse is not None:
        inverse = ctypes.pointer(inverse.struct())
    system = System(
        ctypes.pointer(c), images, len(terms), 0.0, 0.0, at_t, at_z, inverse
    )
    if near is not None:
        near.pairs = paired
        system.grid = ctypes.pointer(near)
    if places is not None:
        few = Apart(places, pool)
        system.parts = ctypes.pointer(few.parts)
    run = Admm(
        system,
        (Split * len(splits))(*splits),
        _hooks(pool, [own[0] for own in steps], monitor, precond, plainly),
        *(len(splits), n, iters),
        *(_doubles(rhos), len(rhos), alpha, inner["tol"], inner.get("drop", 0.0)),
        inner["iters"],
        *(balance.abstol, balance.reltol, balance.mu, balance.tau_max),
        *(at_b, at_t, hz, hu, fresh, int(started), int(balance.wanted)),
        *(int(balance.move), int(balance.dynamic_tau), int(balance.relative)),
        *(int(hogwild), int(image_only), int("x" in away), 0, 0.0, 0),
    )
    try:
        launch("admm", pool, run)
    finally:
        if away or b.device != device:
            _settle(device)
    duals = [pool.buffers[u] for u in duals]
    if not image_only:
        for g, s, u in zip(G, splits, duals, strict=True):
            if type(g) is Strained:
                g.add(pool.buffers[s.field], u)
    return x, duals, run.rho


def _joint(prior, ndim: int) -> tuple[int, ...]:
    """The axes that a total variation, or its derivative, shrinks together."""
    joint = getattr(prior, "_joint", None)
    return prior.joint_axes if joint is None else joint(ndim)


def one_array(prior, g, balance, like: torch.Tensor) -> bool:
    """Whether ADMM holds one array for this prior instead of two: see ``Split``
    in runtime/solvers.h.  Its proximal step then takes a few operations an
    entry, on the image or on finite differences of it; and the residuals,
    which need both apart, are not wanted."""
    from . import priors as P

    if balance is not None and balance.wanted:
        return False
    if g is None:
        if type(prior) in (P.L1, P.Tangent):
            return layout(like.shape, prior.joint_axes) is not None
        return type(prior) in (P.L2, P.NonNegative)
    if type(g) is Strained:
        found = pieces(prior, g.oshape) or [(0, g.oshape, prior)]
        return grid(like.shape, g) is not None and all(
            type(p) in (P.L1, P.Tangent) and layout(part, p.joint_axes) is not None
            for _, part, p in found
        )
    if type(prior) not in (P.TotalVariation, P.Tangent) or type(g) is not Gradient:
        return False
    joint = _joint(prior, len(g.oshape))
    return grid(like.shape, g) is not None and layout(g.oshape, joint) is not None


def in_pairs(prior, g, balance, like: torch.Tensor) -> bool:
    """Whether ADMM's step for ``prior`` can take two neighbours of a real image along
    its last axis as one entry of ``like``, each shrunk by itself."""
    from . import priors as P

    if type(prior) not in (P.TotalVariation, P.L1, P.L2, P.NonNegative):
        return False
    if g is not None and type(g) is not Gradient:
        return False
    if type(prior) in (P.TotalVariation, P.L1):
        ndim = like.dim() + (g is not None)
        joint = prior.joint_axes if g is None else _joint(prior, ndim)
        if (ndim - 1) in {a % ndim for a in joint}:
            return False  # both numbers count for one magnitude
    return one_array(prior, g, balance, like)


#: More iterations than this ask for more digits than halves have: in directions that
#: the data hardly see, what each one rounds adds up.
ROUGH = 200


def halves() -> bool:
    """MRLANG_HALVES=0: nothing in half precision, to compare."""
    return os.environ.get("MRLANG_HALVES", "") != "0"


def halved(prior, g, balance, like: torch.Tensor, rough: bool) -> bool:
    """Whether that one array is in half precision (runtime/common/halves.h): that of
    total variation, plain or generalized, with one or more images a direction, for a
    ``rough`` solve: nobody sees that array, and there are at most ``ROUGH`` iterations.
    The image after a hundred changes by about 1e-4 of its norm.  Without differences it
    is one image, whose errors are the result's: there it stays as it is."""
    if g is None or not rough or like.dtype != torch.complex64:
        return False
    return halves() and one_array(prior, g, balance, like)


def movable(
    priors, G, balance, x0, precond, like, rough=False
) -> tuple[list, list[float]]:
    """The arrays of ADMM that only its own passes touch, least used first,
    and their sizes as a multiple of the image.

    What a prior's transform reads or writes is not among them, nor what a
    compiled low-rank or wavelet step works in, nor the residual where a
    preconditioner reads it."""
    from . import priors as P

    if balance.wanted:  # G^H u and G^H z are taken of all of them
        return [], []
    each = list(enumerate(zip(G, priors, strict=True)))
    single = {j for j, (g, p) in each if one_array(p, g, balance, like)}
    found = [
        ("u", j)
        for j, g in enumerate(G)
        if j not in single and (g is None or x0 is None)
    ]
    for j, (g, p) in each:
        inside = pieces(p, like.shape) or [(0, None, p)]
        called = any(
            isinstance(q, (*P.STEPS, P.Slope, P.Average, P.Normalized))
            for *_, q in inside
        )
        if j in single or (g is None and not called):
            found.append(("z", j))
    if all(g is None or j in single for j, g in enumerate(G)):
        found.append("x")
    if precond is None:
        found.append("r")
    sizes = []
    for k in found:
        n = 1.0
        if type(k) is tuple:
            g, p = G[k[1]], priors[k[1]]
            n = 1.0 if g is None else math.prod(g.oshape) / max(like.numel(), 1)
            n *= 0.5 if halved(p, g, balance, like, rough) else 1.0
        sizes.append(n)
    return found, sizes


class Point(ctypes.Structure):
    _fields_ = [
        ("normal", _Program),
        ("adjoint", _Program),
        ("inverse", ctypes.POINTER(_Program)),
        ("damped", ctypes.POINTER(_Program)),
    ]


_EVALUATE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
)
_PREPARE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_double
)
_PENALTY = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_double)
)


SINGLE = 64 << 20


class Newton(ctypes.Structure):
    _fields_ = [
        ("encoding", ctypes.POINTER(_Program)),
        ("points", ctypes.POINTER(Point)),
        ("evaluate", _EVALUATE),
        ("prepare", _PREPARE),
        ("monitor", _MONITOR),
        ("context", ctypes.c_void_p),
        *[(n, ctypes.c_int64) for n in ("n", "m", "iters", "cg_iters", "cg_check")],
        ("weights", ctypes.POINTER(ctypes.c_double)),
        *[(n, ctypes.c_double) for n in ("cg_tol", "damping", "energy")],
        *[(n, ctypes.c_int32) for n in ("x", "centre", "held", "images")],
        *[(n, ctypes.c_int32) for n in ("normal_images", "data", "z", "taken")],
        ("single", ctypes.c_int32),
        ("inner", ctypes.POINTER(Fista)),
        ("turns", ctypes.POINTER(ctypes.c_int64)),
        ("products", ctypes.c_int64),
        ("step", ctypes.c_double),
        ("relaxed", ctypes.c_int64),
        ("ratio", ctypes.c_double),
        ("search", ctypes.c_int32),
        ("penalty", _PENALTY),
        ("misfit", ctypes.c_double),
    ]


@dataclasses.dataclass(frozen=True)
class Shrinks:
    """What ``gauss_newton`` takes for a prior: the most iterations of fista in
    each step, the operator that ``lam`` comes with, the length of a step
    relative to the longest safe one, and the products for the eigenvalue."""

    prior: object
    turns: Sequence[int]
    ridge: object
    step: float
    products: int


def gauss_newton(
    problem,
    x0,
    centre,
    energy,
    weights,
    damping,
    cg,
    precond,
    monitor,
    relax=(0, 1.0),
    shrinks: Shrinks | None = None,
    search: bool = False,
) -> torch.Tensor:
    """Gauss-Newton on a ``_model._Problem``, see runtime/solvers.h.  ``weights``
    are lam for every step, ``centre`` what it pulls to (None: zero), ``cg`` the
    iterations and the tolerance of the linear solves.

    Holds x and the four vectors of a linear solve, the images twice beside the
    data, and the model's derivative with its point; with ``damping`` one more
    vector and, up to ``SINGLE`` bytes, a second derivative.  Beyond, a step
    that is refused costs another evaluation instead.

    ``search`` shortens steps that do not lower the cost.  It holds what ``damping``
    does but the second derivative.

    With ``shrinks`` the linear problems have a prior and are solved by fista
    (BART's moba), in the arrays of cg and what the prior needs for coefficients.
    """
    # Where every image has an encoding of its own the images of all coils are
    # held nowhere, and the gradient comes from the model's side, with the misfit.
    # Not where there are two derivatives.
    real, valued = not x0.is_complex(), damping > 0 or search
    framed = problem.framed is not None and damping == 0
    dtype = (problem.y if framed else problem.b).dtype

    def vector(v: torch.Tensor) -> torch.Tensor:
        return v.detach().to(dtype).resolve_conj().contiguous()

    x = x0.detach().to(dtype, copy=True).contiguous()
    pool = Pool([torch.empty_like(x) for _ in range(4)])
    room = -1 if shrinks is None else _shares(shrinks.prior, pool, x)
    at_x, at_b, at_s, at_n, size, width = pool.add(x), -1, -1, -1, 0, 0
    if not framed:
        b = vector(problem.b)
        size, width = b.numel(), b.element_size()
        at_b, at_s = pool.add(b), pool.new(b.shape)
        at_n = at_s if problem.E is None else pool.new(b.shape)
    at_c = -1 if centre is None else pool.add(vector(centre))
    held = pool.new(x.shape) if valued or (framed and shrinks) else -1
    lands = held if shrinks else 1  # the gradient, where cg expects it
    at_z = -1 if precond is None else CG_Q
    points, kept = (Point * 2)(), [{}, {}]
    if framed and not (shrinks or search):
        held = lands
    encoding = None if at_s == at_n else Program(problem.E.N, pool)
    whole = (_Program * 1)()

    def refresh() -> None:
        """An operator made on the way can have added arrays."""
        now = pool.pointers()
        for c in (whole[0], *(c for p in points for c in (p.normal, p.adjoint))):
            c.buffers = now
        for k in kept:
            for name in ("inverse", "damped"):
                if name in k:
                    k[name][1].buffers = now

    from ._smooth import _dot

    def evaluate(_context, i: int, at: int, derivative: int) -> int:
        def call() -> None:
            v, k = pool.buffers[at], kept[i]
            if real:  # what the products leave beside it is no unknown
                v.imag.zero_()
            # A derivative holds its point, which here is a buffer of the solver.  It
            # stays as it is until the next derivative, but not in a search.
            holds = search if framed else derivative
            v = v.real.clone() if real else v.clone() if holds else v
            if framed:
                # The last derivative goes before there is another.  (A structure
                # of ctypes holds on to what a pointer had before a None.)
                k.clear()
                points[i].normal = _Program()
                points[i].damped = ctypes.pointer(_Program())
                gradient, normal, J = problem.step(v, precond is not None)
                if search:
                    # The coils are linear, so F(x) = J c with c = x without maps:
                    # |y - F(x)|^2 = |y|^2 - 2 <c, gradient> - <c, J^H E^H E J c>.
                    c = pool.buffers[2].copy_(v)  # free between two solves
                    c[: problem.framed.G.maps] = 0
                    run.misfit = energy - 2 * _dot(c, gradient) - _dot(c, normal(c))
                pool.buffers[lands].copy_(gradient)
                k["J"], k["normal"] = J, normal
                k["programs"] = [Program(normal, pool)]
                points[i].normal = k["programs"][0].struct()
                refresh()
                return
            s = pool.buffers[at_s]
            if not derivative:
                s.copy_(problem.inner._evaluate(v))
                return
            y, J = problem.inner._approximate(v, k.get("J"))
            s.copy_(y)
            if J is k.get("J"):
                return  # the same arrays with other numbers in them
            k["J"], k["normal"] = J, problem.normal(J)
            k["programs"] = [Program(op, pool) for op in (k["normal"], J.H)]
            points[i].normal, points[i].adjoint = (p.struct() for p in k["programs"])
            refresh()

        return pool.guard(call)

    def prepare(_context, i: int, lam: float) -> int:
        def call() -> None:
            op = around(precond, kept[i]["J"], lam)
            points[i].inverse = None
            kept[i].pop("inverse", None)
            if op is None:
                return
            bound = bind(op, (), pool.buffers[0])
            bound.set(0.0, lam)
            program = Program(bound.op, pool)
            kept[i]["inverse"] = program, program.struct()
            points[i].inverse = ctypes.pointer(kept[i]["inverse"][1])
            refresh()

        return pool.guard(call)

    def damp(_context, i: int, lam: float) -> int:
        def call() -> None:
            kept[i].pop("damped", None)
            op = kept[i]["normal"] + lam * shrinks.ridge
            program = Program(op, pool)
            kept[i]["damped"] = program, program.struct()
            points[i].damped = ctypes.pointer(kept[i]["damped"][1])
            pool.buffers[1].copy_(noise(x))
            refresh()

        return pool.guard(call)

    def penalty(_context, at: int, value) -> int:
        def call() -> None:
            v = pool.buffers[at]
            if real:
                v.imag.zero_()
            pulled = _dot(v, shrinks.ridge(v))
            worth = shrinks.prior._cost(v.real.contiguous() if real else v)
            value[0] = 2 * float(worth) + pulled

        return pool.guard(call)

    def watch(_context, i: int, at: int) -> int:
        # The caller may keep what it is shown.
        v = pool.buffers[at]
        return pool.guard(lambda: monitor(i, v.real.clone() if real else v.clone()))

    if encoding is not None:
        whole[0] = encoding.struct()
    points[0].normal.buffers = pool.pointers()
    inner, turns = None, ()
    if shrinks is not None:
        turns, prepare = shrinks.turns, damp
        g = ProxStep(shrinks.prior, x.shape, pool, sum(turns) + len(turns), False, room)
        inner = Fista(None, ctypes.pointer(g.struct()), _hooks(pool, [g], None))
        inner.n, inner.check, inner.started = x.numel(), 1, 1
        inner.p, inner.q, inner.r = 1.0, 1.0, 4.0
    asks = precond is not None or shrinks is not None
    run = Newton(
        ctypes.pointer(whole[0]) if encoding is not None else None,
        points,
        _EVALUATE(evaluate),
        _PREPARE(prepare) if asks else _PREPARE(),
        _MONITOR(watch) if monitor else _MONITOR(),
        None,
        *(x.numel(), size, len(weights), cg["iters"], cg.get("check", 5)),
        _doubles(weights),
        *(cg["tol"], damping, energy),
        *(at_x, at_c, held, at_s, at_n, at_b, at_z, 0),
        # Bytes of a derivative: a matrix per voxel.
        size * width * x.shape[0] > SINGLE,
        ctypes.pointer(inner) if inner is not None else None,
        (ctypes.c_int64 * len(turns))(*turns),
        *((shrinks.products, shrinks.step) if shrinks is not None else (0, 0.0)),
        *(*relax, search),
        _PENALTY(penalty) if search and shrinks is not None else _PENALTY(),
    )
    try:
        _launch("gauss_newton", pool, ctypes.byref(run))
    finally:
        run = None  # it holds ``evaluate``, which holds it
    return x.real.to(x0.dtype).contiguous() if real else x


_ENERGY = ctypes.CFUNCTYPE(
    ctypes.c_int,
    *(ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
)


class Smooth(ctypes.Structure):
    _fields_ = [
        ("normal", ctypes.POINTER(_Program)),
        ("energy", _ENERGY),
        ("monitor", _MONITOR),
        ("context", ctypes.c_void_p),
        *[(n, ctypes.c_int64) for n in ("n", "iters")],
        *[(n, ctypes.c_double) for n in ("c", "tol", "step", "low", "high")],
        *[(n, ctypes.c_int32) for n in ("b", "result", "rooms")],
    ]


def smooth(
    normal, b, prior, x0, iters, tol, step=None, monitor=None, bounds=None
) -> torch.Tensor:
    """The minimizer of an energy with a gradient beside the data's term, by the
    loops of runtime/smooth.h: ``nmapg``, or ``downhill`` within ``bounds`` of the
    sum's curvature.  ``normal`` may be a number c: the data's term is then
    ``c/2 |x - b|^2``, and no products are held.  Arrays: 10, 7 or 3, and b."""
    b = b.contiguous()
    alone = isinstance(normal, float)
    rooms = 3 if bounds is not None else 7 if alone else 10
    pool = Pool([torch.empty_like(b) for _ in range(rooms)])
    pool.buffers[0].copy_(b if x0 is None else x0)
    at_b, program = pool.add(b), None if alone else Program(normal, pool)

    def watch(_context, i: int, at: int) -> int:
        return pool.guard(lambda: monitor(i, pool.buffers[at]))

    c = None if alone else program.struct()
    run = Smooth(
        None if alone else ctypes.pointer(c),
        _energy(prior, pool, bounds is None),
        _MONITOR(watch) if monitor else _MONITOR(),
        None,
        *(b.numel(), iters),
        *(normal if alone else 0.0, tol, step or 0.0),
        *((0.0, 0.0) if bounds is None else bounds),
        *(at_b, 0, rooms),
    )
    name = "nmapg" if bounds is None else "downhill"
    _launch(name, pool, ctypes.byref(run), pool.pointers())
    return pool.buffers[run.result]


def _energy(prior, pool: Pool, valued: bool):
    """The energy of ``prior`` at a buffer of ``pool``, and its gradient, added to
    another; its value then only if ``valued``."""

    def energy(_context, at: int, into: int, out) -> int:
        def call() -> None:
            x = pool.buffers[at]
            if into < 0:
                out[0] = float(prior(x))
                return
            if hasattr(prior, "_climb"):
                out[0] = prior._climb(x, pool.buffers[into], valued)
                return
            value, g = prior._both(x)
            pool.buffers[into].add_(g)
            out[0] = float(value)

        return pool.guard(call)

    return _ENERGY(energy)


BETWEEN, BALL, HOST_SIDE = range(3)


class Unknown(ctypes.Structure):
    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("x", "m", "v", "g", "w")],
        ("steps", ctypes.POINTER(ctypes.c_double)),
        *[(n, ctypes.c_int64) for n in ("n", "t")],
        ("at", Layout),
        *[(n, ctypes.c_double) for n in ("low", "high")],
        *[(n, ctypes.c_int32) for n in ("constraint", "wide", "pairs", "halves")],
    ]


_SLOPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int64)
_PROJECT = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
)
_VALUE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
)


class Descent(ctypes.Structure):
    _fields_ = [
        ("of", ctypes.POINTER(Unknown)),
        *[(n, ctypes.c_int64) for n in ("count", "iters")],
        *[(n, ctypes.c_double) for n in ("beta1", "beta2", "eps")],
        ("slope", _SLOPE),
        ("project", _PROJECT),
        ("monitor", _VALUE),
        ("energy", _ENERGY),
        ("context", ctypes.c_void_p),
        ("normal", ctypes.POINTER(_Program)),
        ("b", ctypes.c_void_p),
        ("lam", ctypes.c_double),
        ("taken", ctypes.c_int64),
    ]


class Moving:
    """One unknown of ``adam``, its moments, and its constraint as C++ takes it:
    bounds, a ball, or on the host's side whatever else has a ``prox``."""

    LARGE = 32 << 20  # bytes, from which on the moments are in halves

    def __init__(self, x: torch.Tensor, prior, steps) -> None:
        self.x, self.prior, self.steps = x, prior, steps
        own = self.struct = Unknown(steps=steps, n=x.numel(), high=math.inf)
        own.low, own.pairs = -math.inf, int(x.is_complex())
        own.wide = int(x.dtype in (torch.float64, torch.complex128))
        own.n *= 1 + own.pairs
        groups = None if prior is None else self._constrain(prior)
        own.halves = int(own.constraint == BETWEEN and halved_history(x))
        if own.halves:  # as `halve` lays them out: all zero is zero
            count = x.numel() + -(-x.numel() // RUN)
            self.m = x.new_zeros(count, dtype=torch.float32)
            self.v = torch.zeros_like(self.m)
        else:
            self.m = torch.zeros_like(x)
            real = x.real.dtype if own.pairs else x.dtype
            self.v = (
                torch.zeros_like(x)
                if groups is None
                else x.new_zeros(groups, dtype=real)
            )
        own.x, own.m, own.v = (a.data_ptr() for a in (x, self.m, self.v))

    def _constrain(self, prior) -> int | None:
        """Sets the constraint; the second moments it needs, None for one a number."""
        from .priors import Ball, Box, NonNegative

        own, of = self.struct, type(prior)
        if of is NonNegative:
            own.low = 0.0
        elif of is Box and all(_number(v) for v in (prior.low, prior.high)):
            own.low, own.high = float(prior.low), float(prior.high)
        else:
            axes = getattr(prior, "joint_axes", ())
            at = None
            if of is Ball and _number(prior.radius):
                at = layout(self.x.shape, axes)
            if at is None:
                own.constraint = HOST_SIDE
                return None
            own.constraint, own.at, own.high = BALL, at, float(prior.radius)
            return at.kept[0] * at.kept[1]
        return None

    def along(self, g: torch.Tensor | None) -> list[torch.Tensor]:
        """Takes the gradient; what has to live until the update."""
        self.struct.g = self.struct.w = None
        if g is None:
            return []
        held = [g.resolve_conj().resolve_neg().contiguous()]
        self.struct.g = held[0].data_ptr()
        together = getattr(self.prior, "together", None)
        if self.struct.constraint == HOST_SIDE and together is not None:
            size = together(held[0])  # the same number for all that are tied
            size = torch.complex(size, size) if g.is_complex() else size
            held.append(size.contiguous())
            self.struct.w = held[1].data_ptr()
        return held

    def project(self, step: float) -> None:
        prox = getattr(self.prior, "prox", self.prior)
        new = prox(self.x.detach(), step)
        if new.data_ptr() != self.x.data_ptr():
            self.x.copy_(new)


def _number(v) -> bool:
    return isinstance(v, int | float) or (isinstance(v, torch.Tensor) and not v.dim())


def descent(
    unknowns: Sequence[Moving],
    slope: Callable[[int], bool] | None,
    iters: int,
    betas,
    eps: float,
    *,
    fit=None,
    monitor: Callable[[int, float], bool] | None = None,
) -> int:
    """The loop of runtime/adam.h; returns the updates.  ``slope(i)`` gives every
    unknown its gradient and says whether that is enough.  Or it is None and ``fit =
    (normal, b, lam, prior)`` has all of the objective: only the prior's energy and
    ``monitor(i, value)`` are called from C++ then."""
    of = (Unknown * len(unknowns))(*(u.struct for u in unknowns))
    for u, own in zip(unknowns, of, strict=True):
        u.struct = own  # where C++ looks
    pool = Pool([unknowns[0].x.detach()])

    def told(call: Callable[[], bool]) -> int:
        said = []
        if pool.guard(lambda: said.append(call())):
            return -1
        return int(said[0])

    def project(_context, i: int, k: int) -> int:
        return pool.guard(lambda: unknowns[k].project(unknowns[k].steps[i]))

    run = Descent(of, len(unknowns), iters, *betas, eps)
    if slope is not None:
        run.slope = _SLOPE(lambda _context, i: told(lambda: slope(i)))
    if any(u.struct.constraint == HOST_SIDE for u in unknowns):
        run.project = _PROJECT(project)
    if monitor is not None:
        run.monitor = _VALUE(lambda _context, i, value: told(lambda: monitor(i, value)))
    if fit is not None:
        normal, b, lam, prior = fit
        pool.new(b.shape)
        program = Program(normal, pool)
        c = program.struct()
        run.normal, run.b, run.lam = ctypes.pointer(c), b.data_ptr(), lam
        if prior is not None:
            run.energy = _energy(prior, pool, monitor is not None)
    _run("descent", pool, run)
    return run.taken


class Curved(ctypes.Structure):
    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("x", "d", "pairs", "g")],
        ("n", ctypes.c_int64),
        *[(n, ctypes.c_int32) for n in ("wide", "halves")],
    ]


_BOTH = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double))


class Lbfgs(ctypes.Structure):
    _fields_ = [
        ("of", ctypes.POINTER(Curved)),
        *[(n, ctypes.c_int64) for n in ("count", "iters", "memory")],
        *[(n, ctypes.c_double) for n in ("step", "ftol", "gtol")],
        ("slope", _BOTH),
        ("monitor", _VALUE),
        ("energy", _ENERGY),
        ("context", ctypes.c_void_p),
        ("normal", ctypes.POINTER(_Program)),
        ("b", ctypes.c_void_p),
        *[(n, ctypes.c_double) for n in ("lam", "base")],
        ("taken", ctypes.c_int64),
        ("value", ctypes.c_double),
    ]


def lbfgs(
    xs: Sequence[torch.Tensor],
    slope: Callable[[], tuple[float, list[torch.Tensor]]] | None,
    iters: int,
    memory: int,
    step: float,
    ftol: float,
    gtol: float,
    *,
    fit=None,
    monitor: Callable[[int, float], bool] | None = None,
) -> int:
    """The loop of runtime/lbfgs.h on ``xs`` in place; returns the iterations.
    ``slope()`` gives the value and a gradient for every array, that of its shape and
    precision.  Or it is None and ``fit = (normal, b, lam, prior, base)`` has all of the
    objective; what ``b`` held is lost then."""
    memory = max(1, min(memory, iters))
    of, arrays = (Curved * len(xs))(), []
    for x, own in zip(xs, of, strict=True):
        own.n, own.wide = x.numel(), int(x.dtype in (torch.float64, torch.complex128))
        own.n *= 1 + x.is_complex()
        own.halves = halved_history(x)
        d = torch.empty_like(x)
        kind = (
            torch.int16 if own.halves else torch.float64 if own.wide else torch.float32
        )
        pairs = torch.empty(2 * memory * own.n, dtype=kind, device=x.device)
        arrays.append((d, pairs))
        own.x, own.d, own.pairs = x.data_ptr(), d.data_ptr(), pairs.data_ptr()
    pool = Pool([xs[0].detach()])
    if any(own.wide for own in of):  # the module whose sums are in double
        pool.dtype = torch.complex128
    held: list[torch.Tensor] = []

    def slopes(_context, out) -> int:
        def call() -> None:
            held.clear()  # those of the last trial, before the loss needs memory
            out[0], gradients = slope()
            for own, g in zip(of, gradients, strict=True):
                held.append(g.resolve_conj().resolve_neg().contiguous())
                own.g = held[-1].data_ptr()

        return pool.guard(call)

    def watch(_context, i: int, value: float) -> int:
        said = []
        if pool.guard(lambda: said.append(monitor(i, value))):
            return -1
        return int(said[0])

    run = Lbfgs(of, len(xs), iters, memory, step, ftol, gtol)
    if slope is not None:
        run.slope = _BOTH(slopes)
    if monitor is not None:
        run.monitor = _VALUE(watch)
    if fit is not None:
        normal, b, lam, prior, base = fit
        pool.new(b.shape)
        pool.add(arrays[0][0])
        program = Program(normal, pool)
        c = program.struct()
        run.normal, run.b, run.lam = ctypes.pointer(c), b.data_ptr(), lam
        run.base = base
        if prior is not None:
            run.energy = _energy(prior, pool, True)
    _run("lbfgs", pool, run)
    return run.taken


def halved_history(x: torch.Tensor) -> bool:
    """Whether what ``adam`` or ``lbfgs`` remembers of ``x`` is in half precision."""
    large = x.numel() * x.element_size() >= Moving.LARGE
    return halves() and x.dtype == torch.complex64 and large


RUN = 256  # entries of an array in halves that share a unit


def halve(x: torch.Tensor) -> torch.Tensor:
    """The entries of ``x`` in half precision and then the units of every ``RUN`` of
    them (``Stored`` in runtime/common/halves.h)."""
    x, n = x.contiguous(), x.numel()
    out = x.new_empty(n + -(-n // RUN), dtype=torch.float32)
    _converted("halve", x, out, n)
    return out


def unhalve(half: torch.Tensor, shape) -> torch.Tensor:
    x = torch.empty(shape, dtype=torch.complex64, device=half.device)
    _converted("unhalve", half, x, x.numel())
    return x


def _converted(name: str, given: torch.Tensor, out: torch.Tensor, n: int) -> None:
    kind = given.device.type
    fn = getattr(solver_library(kind), f"mrlang_{kind}_{name}")
    at = given.data_ptr(), out.data_ptr(), n
    if kind == "cpu":
        fn(*at, torch.get_num_threads())
        return
    with torch.cuda.device(given.device):
        fn(*at, None, torch.cuda.current_stream().cuda_stream)


def describe(normal, priors, like: torch.Tensor) -> str:
    """See ``_solvers.solver_plan``."""
    if library(like) is None:
        return (
            "the whole loop is Python code: there is no C++ module for "
            f"{like.dtype} on {like.device.type}"
        )
    shape, lines = tuple(like.shape), []
    # Nothing runs, so one array stands for all.
    pool = Pool([like.contiguous()] * 4)

    def line(what: str, why: Sequence[str]) -> None:
        lines.append(f"  {what}: " + (f"calls Python ({'; '.join(why)})" if why else "in C++"))  # fmt: skip # noqa: E501

    line("normal operator", Program(normal, pool).why)
    for p in priors:
        G = p.transform(shape) if hasattr(p, "transform") else None
        if type(G) is Strained:
            inside = one_array(p, G, None, like)
            line(repr(p), [] if inside else ["its axes are too many for the passes"])
            continue
        step = ProxStep(p, shape if G is None else G.oshape, pool, 1, True, 3)
        why = [step.why] if step.why else []
        if G is not None:
            why += [w for op in (G, G.H, G.N) for w in Program(op, pool).why]
        line(getattr(p, "__name__", None) or repr(p), why)
    calls = any("calls Python" in text for text in lines)
    head = "calls Python in every iteration" if calls else "stays in C++"
    return "\n".join([f"the loop on {like.device.type} {head}", *lines])
