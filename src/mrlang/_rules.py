"""The rules that decide what a product becomes, asked of the C++ library.

The rules are in ``runtime/common/rules.h``, written once: the compiler
uses them when the kernels are built, and this module asks the same source
(``rules_cpu_*.so``) about the product the user wrote.  Python only
describes the factors; it decides nothing here.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from ._linop import FFT, LinearOperator, Mix, Multiply, Pad, _Adjoint
from ._runtime import rules_library

#: ``Part`` of rules.h.
PARTS = (None, "load", "middle", "store", "tail", "transform", "back", "fill", "crop")
#: ``Lines::State`` of rules.h.
STATES = (None, "forward", "adjoint", "normal")


@dataclass(frozen=True)
class Passes:
    """What the line-kernel rules make of a product."""

    state: str  # "forward", "adjoint", or "normal": a transform and its adjoint
    stages: int
    parts: tuple[tuple[str, int], ...]  # for each factor: its part, its stage

    def text(self, factors) -> str:
        return ", ".join(
            f"{type(_plain(f)[0]).__name__}{'.H' if _plain(f)[1] else ''}: {part}"
            + (f" of stage {stage + 1}" if self.stages > 1 else "")
            for f, (part, stage) in zip(factors, self.parts, strict=True)
        )


def _plain(f: LinearOperator) -> tuple[LinearOperator, bool]:
    adjoint = False
    while isinstance(f, _Adjoint):
        f, adjoint = f.op, not adjoint
    return f, adjoint


def describe(factors) -> list[int]:
    """The factors, in the order of application, as rules.cpp reads them."""
    out = [len(factors)]
    for f in factors:
        f, adjoint = _plain(f)
        kind, flags, axes = 0, 0, ()
        if isinstance(f, Pad):
            kind, flags = 3, 1 if f.corner else 0
        elif isinstance(f, FFT):
            kind, axes = 2, tuple(f.axes)
            flags = (2 if f.centered else 0) | (
                4 if getattr(f, "inverse", False) else 0
            )
        elif isinstance(f, Mix):
            kind, flags = 4, 8 if f.packed else 0
        elif isinstance(f, Multiply) and not f.pairs:
            kind = 1
        if len(axes) > 4:
            kind, axes = 0, ()
        out += [kind, int(adjoint), flags, len(axes), *axes, *([0] * (4 - len(axes)))]
    return out


def passes(op: LinearOperator) -> Passes | None:
    """The passes of line transforms ``op`` becomes, or None where the
    rules do not take it (or the library is not built)."""
    lib = rules_library()
    if lib is None:
        return None
    factors = list(reversed(op._factors()))  # the order of application
    if not factors:
        return None
    words = describe(factors)
    given = (ctypes.c_int64 * len(words))(*words)
    found = (ctypes.c_int32 * (2 + 2 * len(factors)))()
    if not lib.mrlang_cpu_rules(given, found):
        return None
    parts = tuple(
        (PARTS[found[2 + 2 * i]], found[3 + 2 * i]) for i in range(len(factors))
    )
    return Passes(STATES[found[0]], found[1], parts)


#: ``Along`` of rules.h: what a factor does along one axis of its output.
SAME, EACH, MIXES, RESIZES, UNKNOWN = range(5)
LABELS = ("same", "each", "mixes", "resizes", "unknown")


def along(f: LinearOperator) -> tuple[int, ...]:
    """One label for each axis of ``f``'s output: the whole axis at once
    (``mixes``), a weight of its own at every place (``each``), or every
    place alike (``same``).  Liberman and Poser's fully connected,
    independent and shared, for operators in place of layers.

    Read off what the operator is made of; an operator this does not know
    says ``unknown`` along every axis, and no rule assumes anything of it.
    """
    f, _ = _plain(f)  # an adjoint acts along the same axes
    rank = max(len(f.oshape), len(f.ishape))
    if isinstance(f, FFT):
        return tuple(MIXES if a in f.axes else SAME for a in range(rank))
    if isinstance(f, Pad):
        return tuple(
            RESIZES if a != b else SAME for a, b in zip(f.ishape, f.oshape, strict=True)
        )
    if isinstance(f, Mix):
        varies = _varies(f.weights, rank, skip=1)
        return tuple(MIXES if a == f.axis else varies[a] for a in range(rank))
    if isinstance(f, Multiply) and not f.pairs:
        return _varies(f.weights, rank)
    return (UNKNOWN,) * rank


def _varies(weights, rank: int, skip: int = 0) -> tuple[int, ...]:
    """``each`` along the axes a weight has more than one value on, aligned
    at the end as broadcasting aligns them; ``same`` along the others."""
    from ._linop import resolved

    shape = tuple(resolved(weights).shape)[skip:]
    shape = (1,) * (rank - len(shape)) + shape[-rank:] if rank else ()
    return tuple(EACH if n != 1 else SAME for n in shape)


def separable(op: LinearOperator) -> tuple[bool, ...] | None:
    """For each axis of ``op``'s output, whether the product can be applied
    in pieces along it: no factor mixes or resizes it."""
    lib = rules_library()
    if lib is None or not hasattr(lib, "mrlang_cpu_rules_separable"):
        return None
    factors = list(reversed(op._factors()))
    rank = len(op.oshape)
    words = [len(factors), rank]
    for f in factors:
        labels = along(f)
        if len(labels) > 8:
            return None
        if len(f.oshape) < len(labels):  # sums its leading axis away
            labels = labels[len(labels) - len(f.oshape) :]
        lead = len(f.oshape) - len(f.ishape)
        words += [lead, len(labels), *labels, *([0] * (8 - len(labels)))]
    given = (ctypes.c_int64 * len(words))(*words)
    found = (ctypes.c_int32 * max(rank, 1))()
    lib.mrlang_cpu_rules_separable.restype = ctypes.c_int64
    if lib.mrlang_cpu_rules_separable(given, found) < 0:
        return None
    return tuple(bool(found[k]) for k in range(rank))
