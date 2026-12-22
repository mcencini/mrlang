"""Operators as programs for the C++ solvers (runtime/solvers.h).

``Program`` turns what the planner decided to run for one application of an
operator into a list of steps between numbered buffers.  Compiled kernels are
called from C++ directly.  A step that has no such form (the NUFFT, a PyTorch
function, an operator the memory planner runs in slabs) is a callback here.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable

import torch

from . import _apply, _stream
from ._algebra import Identity, Zero, _Block, _Scale
from ._linop import LinearOperator
from ._linop import resolved as _resolved

KERNEL, HOST, SCALE, ADD = range(4)
INPUT, OUTPUT = -1, -2
MAX_ARGS = 160


class Step(ctypes.Structure):
    """One step.  Mirrors ``Step`` in runtime/solvers.h."""

    _fields_ = [
        ("fn", ctypes.c_void_p),
        ("args", ctypes.POINTER(ctypes.c_int64)),
        ("factor", ctypes.c_double),
        ("size", ctypes.c_int64),
        ("kind", ctypes.c_int32),
        ("count", ctypes.c_int32),
        ("output_slot", ctypes.c_int32),
        ("input", ctypes.c_int32),
        ("output", ctypes.c_int32),
        ("padding", ctypes.c_int32),
    ]


_HOST = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
)


class _Program(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.POINTER(Step)),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("host", _HOST),
        ("context", ctypes.c_void_p),
        ("count", ctypes.c_int64),
    ]


def _memref(t: torch.Tensor) -> list[int]:
    ptr = t.data_ptr()
    return [ptr, ptr, 0, *t.shape, *t.stride()]


class Program:
    """``op``, an operator or a function of a tensor, as steps between
    ``buffers``: the solver's own arrays, which come first, and the
    intermediate ones, which are added here.  Make it inside
    ``_stream.reserve``, where the planner knows the solver's share of the
    memory."""

    def __init__(self, op, buffers: list[torch.Tensor]) -> None:
        self.device = buffers[0].device
        self.buffers = list(buffers)
        self.steps: list[Step] = []
        self.calls: dict[int, Callable] = {}  # the host's steps, by number
        self.error: BaseException | None = None
        self._kept: list = [op]  # what the steps point into
        self._free: list[int] = []
        if isinstance(op, LinearOperator):
            self._add(op, INPUT, OUTPUT)
        else:
            self._host(op, INPUT, OUTPUT)

    # --- building ---------------------------------------------------------------

    def _temporary(self, shape) -> int:
        """A buffer for ``shape``: a free one of that size, or a new one."""
        size = torch.Size(shape).numel()
        for i, b in enumerate(self._free):
            if self.buffers[b].numel() == size:
                del self._free[i]
                self.buffers[b] = self.buffers[b].view(tuple(shape))
                return b
        self.buffers.append(
            torch.empty(tuple(shape), dtype=torch.complex64, device=self.device)
        )
        return len(self.buffers) - 1

    def _add(self, op: LinearOperator, x: int, y: int) -> None:
        if isinstance(op, _Block) and op.iaxis is None and op.oaxis is None:
            self._sum(op, x, y)
            return
        split = _stream.find_split(op)
        if split is not None and not _stream.choose(split, self.device).whole:
            self._host(lambda v, op=op: _apply._run(op, v), x, y)
            return
        plan = _apply._plan(op, self.device)
        last, at = len(plan.steps) - 1, x
        for i, step in enumerate(plan.steps):
            to = y if i == last else self._temporary(step.op.oshape)
            if step.op is op or not isinstance(step.op, _Block):
                self._one(step, at, to)
            else:
                self._add(step.op, at, to)
            if at >= 0 and i:
                self._free.append(at)
            at = to

    def _one(self, step, x: int, y: int) -> None:
        op = step.op
        if isinstance(op, Identity):
            self._combine(SCALE, 1.0, x, y, op.ishape)
        elif isinstance(op, _Scale) and isinstance(op.value, float):
            self._combine(SCALE, op.value, x, y, op.ishape)
        elif _apply._native(op):
            self._host(op._apply_native, x, y)
        else:
            self._kernel(step, x, y)

    def _sum(self, op: _Block, x: int, y: int) -> None:
        first = True
        for factor, term in op.terms:
            if isinstance(term, Zero):
                continue
            if not isinstance(factor, float):
                # A complex factor: as the operator it makes with its term.
                self._host(
                    lambda v, a=factor, t=term: _apply._run(t, v) * a,
                    x,
                    to := y if first else self._temporary(op.oshape),
                )
                factor = 1.0
            elif isinstance(term, Identity):
                self._combine(SCALE if first else ADD, factor, x, y, op.oshape)
                first = False
                continue
            else:
                to = y if first else self._temporary(op.oshape)
                self._add(term, x, to)
            if not first:
                self._combine(ADD, factor, to, y, op.oshape)
                self._free.append(to)
            elif factor != 1.0:
                self._combine(SCALE, factor, y, y, op.oshape)
            first = False
        if first:
            self._combine(SCALE, 0.0, x, y, op.oshape)

    def _combine(self, kind: int, factor: float, x: int, y: int, shape) -> None:
        size = torch.Size(shape).numel()
        self.steps.append(Step(None, None, factor, size, kind, 0, 0, x, y, 0))

    def _kernel(self, step, x: int, y: int) -> None:
        op = step.op
        like_x, like_y = (
            torch.empty(shape, dtype=torch.complex64, device="meta")
            for shape in (op.ishape, op.oshape)
        )
        args = [0, 0, 0, *like_x.shape, *like_x.stride()]
        for w in map(_resolved, step.weights):
            if not isinstance(w, torch.Tensor):
                args.append(int(w))
            elif w.device != self.device:
                raise ValueError(
                    f"the input is on {self.device} but a weight of the operator "
                    f"is on {w.device}"
                )
            else:
                args += _memref(w)
        slot = len(args)
        args += [0, 0, 0, *like_y.shape, *like_y.stride()]
        if len(args) > MAX_ARGS:
            self._host(lambda v: _apply._run(op, v), x, y)
            return
        packed = (ctypes.c_int64 * len(args))(*args)
        self._kept += [packed, step]
        fn = ctypes.cast(step.fn, ctypes.c_void_p)
        self.steps.append(Step(fn, packed, 0.0, 0, KERNEL, len(args), slot, x, y, 0))

    def _host(self, call: Callable, x: int, y: int) -> None:
        self.calls[len(self.steps)] = call
        self.steps.append(Step(None, None, 0.0, 0, HOST, 0, 0, x, y, 0))

    # --- running ----------------------------------------------------------------

    @property
    def native(self) -> bool:
        """Whether the loop runs without coming back to Python."""
        return not self.calls

    def _call(self, _context, step: int, x: int, y: int) -> int:
        try:
            with torch.no_grad():
                out = self.calls[step](self.buffers[x])
                if out is not self.buffers[y]:
                    self.buffers[y].copy_(out)
            return 0
        except BaseException as error:  # raised again when the loop has stopped
            self.error = error
            return 1

    def struct(self) -> _Program:
        """The C view, valid as long as this object is."""
        self._steps = (Step * len(self.steps))(*self.steps)
        self._pointers = (ctypes.c_void_p * len(self.buffers))(
            *[b.data_ptr() for b in self.buffers]
        )
        # The callback refers back to this object: dropped again in `finish`.
        self._callback = _HOST(self._call)
        return _Program(
            self._steps, self._pointers, self._callback, None, len(self.steps)
        )

    def finish(self, result: int) -> int:
        """Raise what went wrong in a loop that returned ``result``."""
        self._callback = None
        if self.error is not None:
            raise self.error
        if self.device.type == "cuda":
            said = _apply.runtime("cuda").mrlang_cuda_last_error().decode()
            if said:
                raise RuntimeError(f"mrlang CUDA kernel failed: {said}")
        if result < 0:
            raise RuntimeError("a CUDA pass of the solver could not be launched")
        return result
