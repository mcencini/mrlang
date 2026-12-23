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
