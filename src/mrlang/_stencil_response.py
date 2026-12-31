"""Smooth one-sample arithmetic fused after mri.stencil in Linalg."""

from __future__ import annotations

import functools
import math
import struct
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import _equation

_BINARY = {"add": "addf", "sub": "subf", "mul": "mulf", "div": "divf"}
_UNARY = {"sin", "cos", "sqrt", "exp", "log"}


def _literal(value, dtype):
    if not math.isfinite(value):
        raise ValueError("need finite response constants")
    kind = "d" if dtype in (torch.float64, torch.complex128) else "f"
    return "0x" + struct.pack(">" + kind, value).hex().upper()


class _Smooth(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if torch.Tag.nondeterministic_seeded in func.tags:
            raise ValueError("random operations are not pointwise arithmetic")
        if func == torch.ops.aten.detach.default and isinstance(
            args[0], _equation._Named
        ):
            raise ValueError("detaching a stencil response would change derivatives")
        if (
            func == torch.ops.aten._to_copy.default
            and isinstance(args[0], _equation._Named)
            and (kwargs or {}).get("dtype", args[0].dtype) != args[0].dtype
        ):
            raise ValueError("the response must retain the input precision")
        return func(*args, **(kwargs or {}))


def read(function, dtype):
    """Reuse the signal equation reader. Only one scalar can enter or leave."""

    def sample(x):
        with _Smooth():
            y = function(x)
        if not isinstance(y, torch.Tensor) or y.shape != x.shape or y.dtype != x.dtype:
            raise ValueError("preserve the scalar response shape and dtype")
        return y

    try:
        nodes, result = _equation.read(
            sample, torch.empty(2, 1, dtype=dtype, device="cpu")
        )
    except _equation.Unreadable as exc:
        raise ValueError(f"unsupported stencil response: {exc}") from exc
    if nodes.maps or nodes.tables:
        raise ValueError("pointwise responses cannot load maps or tables")
    ops = []
    table = nodes.table()
    for i, (code, a, b, c) in enumerate(table.view(torch.int32)[:, :4].tolist()):
        op = _equation.OPERATIONS[code]
        if op == "load":
            if a != 0 or b != 0 or c not in (0, 1):
                raise ValueError("response must be local to one scalar")
            ops.append(("load", c))
        elif op == "const":
            ops.append(("const", _literal(float(table[i, 2]), dtype)))
        elif op in _BINARY:
            ops.append((op, a, b))
        elif op in _UNARY:
            ops.append((op, a))
        elif op == "pow" and ops[b][0] == "const" and float(table[b, 2]) == 2:
            ops.append(("mul", a, a))
        else:
            raise ValueError(f"unsupported stencil response operation {op}")
    outputs = tuple(t for t in result[0].tolist() if t >= 0)
    if len(outputs) != 1 + dtype.is_complex:
        raise ValueError("the response must preserve all scalar components")
    return Pointwise(dtype, tuple(ops), outputs)


@dataclass(frozen=True)
class Pointwise:
    """One or two output components of a real scalar graph."""

    dtype: torch.dtype
    ops: tuple
    outputs: tuple[int, ...]
    order: int = 0

    @functools.cached_property
    def live_scalars(self):
        """Largest number of live real SSA values in statement order."""
        live = set(self.outputs)
        peak = len(live)
        for i in reversed(range(len(self.ops))):
            if i not in live:
                continue
            live.remove(i)
            op, *args = self.ops[i]
            if op not in ("load", "const"):
                live.update(args)
            peak = max(peak, len(live) + 1)
        return peak

    def needs_library(self):
        """Whether a card has no instruction for a part of this, and the compiler no
        way to write it out."""
        double = self.dtype in (torch.float64, torch.complex128)
        return double and any(op in _UNARY - {"sqrt"} for op, *_ in self.ops)

    @functools.cached_property
    def _columns(self):
        return tuple(self._partial(i) for i in range(len(self.outputs)))

    def partial(self, component):
        return self._columns[component]

    def _partial(self, component):
        """One column of the real Jacobian, represented in the same IR."""
        if self.order >= 2:
            raise NotImplementedError("compiled responses support two derivatives")
        ops = list(self.ops)
        positions = {op: i for i, op in enumerate(ops)}

        def add(*node):
            if node not in positions:
                positions[node] = len(ops)
                ops.append(node)
            return positions[node]

        zero = add("const", _literal(0.0, self.dtype))
        one = add("const", _literal(1.0, self.dtype))
        d = []
        for i, (op, a, *rest) in enumerate(self.ops):
            if op == "load":
                value = one if a == component else zero
            elif op == "const":
                value = zero
            elif op in ("add", "sub"):
                value = add(op, d[a], d[rest[0]])
            elif op == "mul":
                b = rest[0]
                value = add("add", add("mul", d[a], b), add("mul", a, d[b]))
            elif op == "div":
                b = rest[0]
                value = add("div", add("sub", d[a], add("mul", i, d[b])), b)
            elif op == "exp":
                value = add("mul", d[a], i)
            elif op == "sqrt":
                value = add("div", d[a], add("add", i, i))
            elif op == "log":
                value = add("div", d[a], a)
            elif op == "sin":
                value = add("mul", d[a], add("cos", a))
            elif op == "cos":
                value = add("sub", zero, add("mul", d[a], add("sin", a)))
            else:
                raise ValueError("unknown scalar rule")
            d.append(value)
        return Pointwise(
            self.dtype, tuple(ops), tuple(d[i] for i in self.outputs), self.order + 1
        )

    def variants(self):
        yield self
        if self.order < 2:
            for i in range(len(self.outputs)):
                yield from self.partial(i).variants()

    def emit(self, lines, elem, kind):
        def name(i):
            return "%u" if i == 0 and not self.dtype.is_complex else f"%p{i}"

        for i, (op, a, *rest) in enumerate(self.ops):
            if op == "load":
                if self.dtype.is_complex:
                    expr = f"complex.{'im' if a else 're'} %u : {kind}"
                else:
                    # An alias of the scalar input, with no extra FP operation.
                    continue
            elif op == "const":
                expr = f"arith.constant {a} : {elem}"
            elif op in _BINARY:
                expr = f"arith.{_BINARY[op]} {name(a)}, {name(rest[0])} : {elem}"
            elif op in _UNARY:
                expr = f"math.{op} {name(a)} : {elem}"
            else:
                raise ValueError("unknown scalar rule")
            lines.append(f"    {name(i)} = {expr}")
        if self.dtype.is_complex:
            a, b = self.outputs
            lines.append(f"    %result = complex.create {name(a)}, {name(b)} : {kind}")
            return "%result"
        return name(self.outputs[0])
