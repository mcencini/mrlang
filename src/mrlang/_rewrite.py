"""Products of operators, simplified by the compiler's rules.

The rules are MLIR patterns (compiler/lib/Dialect/MRI/NormalRules.cpp),
compiled into ``mrlang-opt`` and into ``rewrite_cpu.so``, which holds MLIR's
rewriter and no code generation.  Python describes the factors, and makes what
the answer names: a factor that was given, a number, or weights worked out from
some that were given.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import struct
from collections.abc import Sequence

import torch

from ._linop import (
    FFT,
    LinearOperator,
    Mix,
    Multiply,
    _Adjoint,
    _coil_energy,
    _gram,
    as_given,
)
from ._runtime import rewrite_library

# As in compiler/lib/Rewriter/Rewriter.cpp.
WORDS, ANSWER = 10, 3
OPAQUE, MULTIPLY, TRANSFORM, MIX, SCALE = 0, 1, 2, 4, 5
PAIRS, PACKED, ISOMETRY, COISOMETRY, HERMITIAN = 1, 2, 4, 8, 16
GIVEN, NUMBER, ENERGY, GRAM = range(4)


def _bits(value: float) -> int:
    return struct.unpack("<q", struct.pack("<d", value))[0]


def _number(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def _plain(f: LinearOperator) -> tuple[LinearOperator, bool]:
    return (f.op, True) if isinstance(f, _Adjoint) else (f, False)


class _Names:
    """A number for each operator of a product.  An operator and its adjoint
    share it, by whichever handle and however often they were made."""

    def __init__(self) -> None:
        self.known: dict = {}

    def __call__(self, f: LinearOperator) -> tuple[int, bool, int]:
        """The number of ``f``, whether ``f`` is the adjoint of the operator
        that has it, and what is known of that operator's inverse."""
        unitary = f._unitary()
        if unitary is not None:
            this, turned, isometry, coisometry = unitary
            if (found := self.known.get(this)) is not None:
                return found
            flags = ISOMETRY * isometry | COISOMETRY * coisometry
            flags |= HERMITIAN * (this == turned)
            back = ISOMETRY * coisometry | COISOMETRY * isometry
            name = len(self.known)
            # An adjoint is described by the operator it is the adjoint of.
            if isinstance(f, _Adjoint):
                self.known[turned] = (name, False, back)
                self.known[this] = (name, True, back)
            else:
                self.known[turned] = (name, True, flags)
                self.known[this] = (name, False, flags)
            return self.known[this]
        g, adjoint = _plain(f)
        own = id(g.__dict__)
        name, first = self.known.setdefault(
            id(g.__dict__.get("_pair", g.__dict__)), (len(self.known), own)
        )
        return name, adjoint != (own != first), 0


def _described(factors: Sequence[LinearOperator], normal: bool) -> list[int] | None:
    """The product as numbers, or None where no rule can apply: each is about
    an operator beside its adjoint, or about a number.  Most products that are
    put together have neither."""
    from ._algebra import _Scale

    names = list(map(_Names(), factors))
    if not any(a[0] == b[0] for a, b in itertools.pairwise(names)):
        if not any(isinstance(f, _Scale) for f in factors):
            return None
    out = [len(factors), int(normal)]
    for f, (name, adjoint, flags) in zip(factors, names, strict=True):
        g, _ = _plain(f)
        kind, rank, axis, re, im = OPAQUE, 0, 0, 0, 0
        into, onto = len(f.ishape), len(f.oshape)
        if adjoint:
            into, onto = onto, into
        if isinstance(g, _Scale):
            z = complex(f.value)
            kind, adjoint, re, im = SCALE, False, _bits(z.real), _bits(z.imag)
        elif isinstance(g, FFT):
            kind = TRANSFORM
        elif isinstance(g, Multiply):
            kind, flags = MULTIPLY, PAIRS * g.pairs
            # Maps may still have to be made (CoilKernels): not asked for.
            rank = as_given(g).dim() if into == onto else onto
        elif isinstance(g, Mix):
            kind, flags, axis = MIX, PACKED * g.packed, g.axis
            w = as_given(g)
            rank = w.dim() if isinstance(w, torch.Tensor) else 64
        out += [kind, int(adjoint), name, flags, into, onto, rank, axis, re, im]
    return out


@functools.lru_cache(maxsize=4096)
def _answer(words: tuple[int, ...]) -> list[int]:
    """What the rules make of a product.  Kept, as the same few products are
    put together again and again: nothing in ``words`` is an array or a size."""
    lib = rewrite_library()
    given = (ctypes.c_int64 * len(words))(*words)
    room = (ctypes.c_int64 * (1 + ANSWER * (words[0] + 1)))()
    if lib.mrlang_cpu_rewrite(given, room):
        raise RuntimeError("the rules cannot read this product")
    return room[: 1 + ANSWER * room[0]]


def rewritten(
    factors: Sequence[LinearOperator], normal: bool = False
) -> list[LinearOperator] | None:
    """The same product with fewer factors, or None where the library is not
    built.  ``normal``: the product is ``A^H A``, where weights may be made to
    avoid an axis (a mask and a basis along the frames)."""
    from ._algebra import Identity, _Scale
    from ._algebra import _plain as plain

    if rewrite_library() is None:
        return None
    words = _described(factors, normal)
    if words is None:
        return list(factors)
    room = _answer(tuple(words))
    out: list[LinearOperator] = []
    for i in range(room[0]):
        what, a, b = room[1 + ANSWER * i : 4 + ANSWER * i]
        if what == GIVEN:
            out.append(factors[a])
        elif what == NUMBER:
            z = plain(complex(_number(a), _number(b)))
            shape = out[-1].ishape if out else factors[0].oshape
            out.append(_Scale(z, shape))
        elif what == ENERGY:
            out.append(_coil_energy(_plain(factors[a])[0]))
        else:
            out.append(_gram(_plain(factors[a])[0], _plain(factors[b])[0]))
    if len(out) == 1 and isinstance(out[0], _Scale) and out[0].value == 1:
        return [Identity(factors[-1].ishape)]
    return out
