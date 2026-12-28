"""The rules that decide what a product becomes, asked of the C++ library.

The rules are in ``runtime/common/rules.h``, written once: the compiler
uses them when the kernels are built, and this module asks the same source
(``rules_cpu_*.so``) about the product the user wrote.  Python only
describes the factors; it decides nothing here.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from ._linop import (
    FFT,
    Joint,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    Ramp,
    RealPart,
    _Adjoint,
)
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
    """The canonical source factors in application order, as rules.cpp reads
    them. Match EmitLines.cpp's described() on the MLIR factor kinds, not its
    subsequent checks of ranks, operand layouts or supported kernel variants.
    Centered FFTs are described without lowering to separate odd-size phases."""
    from ._coils import Made
    from ._gridded import Grid

    out = [len(factors)]
    for f in factors:
        f, adjoint = _plain(f)
        kind, flags, axes = 0, 0, ()
        if isinstance(f, Pad):
            # Pad._emit gives corner precedence when both were requested.
            kind, flags = 3, 1 if f.corner else 16 if f.wraps else 0
        elif isinstance(f, FFT):
            kind, axes = 2, tuple(f.axes)
            flags = 2 if f.centered else 0
            # FFT(inverse=True) emits an adjoint of the ordinary FFT.
            if f._forward is not None:
                adjoint = not adjoint
        elif isinstance(f, Mix):
            kind, flags = 4, 8 if f.packed else 0
        elif isinstance(f, Multiply | Made):
            kind = 1
        elif isinstance(f, RealPart):
            kind = 5
        elif isinstance(f, Joint):
            kind = 6
        elif isinstance(f, Ramp):
            kind, axes = 7, (f.axis,)
        elif isinstance(f, Grid):
            kind = 8
        if len(axes) > 4:
            kind, axes = 0, ()
        out += [kind, int(adjoint), flags, len(axes), *axes, *([0] * (4 - len(axes)))]
    return out


def passes(op: LinearOperator) -> Passes | None:
    """Structural line rules for ``op``, not a kernel availability test.

    None where the rules refuse, the descriptor cannot represent the emitted
    factors one to one, or the library is not built. In particular an odd
    centered FFT lowers to three factors, rather than one source factor.
    """
    lib = rules_library()
    if lib is None or not op._even():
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
        # the weights as they were given: an axis they were expanded along
        # for the kernel's sake is still one they do not vary along
        constant = getattr(f, "_constant", ())
        varies = _varies(f.weights, rank)
        return tuple(SAME if a in constant else v for a, v in enumerate(varies))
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
    if lib is None:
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


def readout(op: LinearOperator) -> tuple[int | None, ...] | None:
    """For each axis of ``op``'s output, the factor (counted in the order
    of application) whose transform along it can be applied to the data
    instead: everything after it treats the axis alike at every place, and
    nothing before it mixes the axis.  None along the other axes."""
    lib = rules_library()
    if lib is None:
        return None
    factors = list(reversed(op._factors()))
    rank = len(op.oshape)
    words = [len(factors), rank]
    for f in factors:
        labels = along(f)
        if len(labels) > 8:
            return None
        if len(f.oshape) < len(labels):
            labels = labels[len(labels) - len(f.oshape) :]
        lead = len(f.oshape) - len(f.ishape)
        plain, adjoint = _plain(f)
        kind = 2 if isinstance(plain, FFT) else 0
        words += [lead, len(labels), *labels, *([0] * (8 - len(labels)))]
        words += [kind, int(adjoint)]
    given = (ctypes.c_int64 * len(words))(*words)
    found = (ctypes.c_int32 * max(rank, 1))()
    lib.mrlang_cpu_rules_readout.restype = ctypes.c_int64
    if lib.mrlang_cpu_rules_readout(given, found) < 0:
        return None
    return tuple(found[k] if found[k] >= 0 else None for k in range(rank))


def decouple(op: LinearOperator):
    """``(reduced, to_data, axes)`` with ``op = to_data.H @ reduced``:
    the transforms along ``axes`` (of the output) taken out of ``op`` and
    applied to the data once, ``to_data(y)``.  ``reduced`` no longer mixes
    those axes, so a reconstruction is one independent problem for each
    place along them.  None where the readout rule finds no such axis.

    The transform is unitary, so least squares with ``reduced`` and
    ``to_data(y)`` is least squares with ``op`` and ``y``.
    """
    from ._linop import _product

    found = readout(op)
    if found is None or all(i is None for i in found):
        return None
    factors = list(reversed(op._factors()))
    moved: dict[int, list[int]] = {}
    for axis, i in enumerate(found):
        if i is not None:
            # the axis as the factor numbers it: no factor after the
            # transform makes or sums a leading axis and mixes nothing
            shift = sum(len(f.oshape) - len(f.ishape) for f in factors[i + 1 :])
            moved.setdefault(i, []).append(axis - shift)
    kept, axes, back = [], [], None
    for i, f in enumerate(factors):
        if i not in moved:
            kept.append(f)
            continue
        plain, adjoint = _plain(f)
        if adjoint or back is not None:
            return None
        rest = tuple(a for a in plain.axes if a not in moved[i])
        if rest:
            kept.append(FFT(plain.ishape, rest, centred=plain.centered))
        shift = len(op.oshape) - len(plain.oshape)
        axes = tuple(a + shift for a in moved[i])
        back = FFT(op.oshape, axes, centred=plain.centered).H
    if back is None or not kept:
        return None
    reduced = _product(list(reversed(kept)))
    return reduced, back, axes
