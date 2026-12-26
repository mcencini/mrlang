"""A normal operator for every kind of weight a way through the transforms can meet.

``tools/build_kernels.py`` writes a way down once: which transforms, zero-filling,
ramps, models.  Maps and patterns come in several kinds, and a product whose kind has no
kernel is cut into three between the coils' images, all of which are then held in memory
(docs/design/any-product.md).  ``completed`` therefore adds, for each way it is given:

- maps as complex64 and as pairs of bfloat16;
- where there are several images, maps they share and maps of their own (not behind a
  signal model), and a pattern or function they share and one each;
- the function in what mrlang keeps it in: float32 on the image's own grid, bfloat16 on
  the finer one of a Toeplitz function; complex too between
  plain transforms and across the coefficients of a basis.

Phases and real parts at the image's end are not among them: they run faster in a kernel
of their own.  Two equal patterns side by side count as their product.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import mrlang as mr
import torch
from mrlang._linop import _product, form

#: What a wrapped-up adjoint is called in front of.
_BACK = "_Adjoint"


def _name(f: mr.LinearOperator) -> str:
    return type(f).__name__


def _within(op: mr.LinearOperator) -> tuple[list, int, int, int] | None:
    """The factors of ``C.H @ .. F.H @ middle @ F .. @ C``, and where the maps'
    adjoint, the middle and the maps are; None for a product that is not one of these.
    """
    factors = list(op._factors())
    names = [_name(f.op) if _name(f) == _BACK else _name(f) for f in factors]
    if "FFT" not in names or {"Fold", "_Lines", "_LineMix"} & set(names):
        return None
    ahead = [i for i, f in enumerate(factors) if type(f) is mr.FFT]
    back = [i for i, f in enumerate(factors) if _name(f) == _BACK and names[i] == "FFT"]
    maps = [i for i, name in enumerate(names) if name == "Coils"]
    if not ahead or not back or len(maps) != 2 or max(back) > min(ahead):
        return None
    start, stop = max(back) + 1, min(ahead)
    middle = factors[start:stop]
    if len(middle) == 2 and _name(middle[0]) == _BACK:
        w = middle[1]
        if isinstance(w, mr.Diagonal) and not w.weights.is_complex():
            factors[start:stop] = [mr.Diagonal(torch.zeros(w.weights.shape), w.ishape)]
            maps[1] -= 1
            stop = start + 1
    return (factors, maps[0], start, maps[1]) if stop == start + 1 else None


def _toeplitz(factors: list) -> bool:
    """Whether the middle is a Toeplitz function: one transform, zeros or ramps."""
    names = [_name(f) for f in factors]
    return names.count("FFT") == 1 and bool({"Pad", "_Ramp"} & set(names))


def _middles(M: mr.LinearOperator, toeplitz: bool, several: bool, plain: bool) -> list:
    narrow = torch.bfloat16 if toeplitz else None
    if type(M) is mr.Mix and M.packed:
        how = {
            "axis": M.axis,
            "packed": True,
            "places": M.places,
            "runs": M.runs,
        }
        w = M.weights.shape
        real, cplx = torch.zeros(w), torch.zeros(w, dtype=torch.complex64)
        both = mr.Mix(real, M.ishape, storage=narrow, **how), mr.Mix(
            cplx, M.ishape, **how
        )
        return [M, *both]
    if type(M) is mr.Diagonal and not M.weights.is_complex():
        grid = M.ishape[1:]
        given = [grid, grid[1:]] if several else [grid]
        own = torch.bfloat16 if M.weights.dtype == torch.bfloat16 else None
        kinds = dict.fromkeys((narrow, own))
        out = [
            mr.Diagonal(torch.zeros(g), M.ishape, storage=s)
            for g in given
            for s in kinds
        ]
        if plain:
            out += [
                mr.Diagonal(torch.zeros(g, dtype=torch.complex64), M.ishape)
                for g in given
            ]
        return out
    return [M]


def variants(op: mr.LinearOperator) -> Iterator[mr.LinearOperator]:
    """The way of ``op`` with every kind of weight, nothing if it is not one."""
    found = _within(op)
    if found is None:
        return
    factors, first, middle, last = found
    C = factors[last]
    whole = sum(len(f.axes) for f in factors if type(f) is mr.FFT)
    several = len(C.ishape) > max(whole, 2)
    shared = (C.oshape[0], 1, *C.ishape[1:])
    given = [(C.oshape[0], *C.ishape)]
    if any(_name(f) == "RealPart" for f in factors):  # one model, one set of maps
        given = [shared]
    elif several:
        given.append(shared)
    names = {_name(f.op) if _name(f) == _BACK else _name(f) for f in factors}
    plain = names == {"Coils", "FFT", "Diagonal"}
    middles = _middles(factors[middle], _toeplitz(factors), several, plain)
    if any(_name(f) == "Pad" and not f.corner for f in factors) and _toeplitz(factors):
        middles = [factors[middle]]  # the doubled grid as written by hand
        given = given[:1] if C.weights.shape[1] == C.ishape[0] else given[-1:]
    for shape in given:
        for storage in (None, torch.bfloat16):
            maps = torch.zeros(shape, dtype=torch.complex64)
            one = mr.Coils(maps, C.ishape, storage=storage)
            for M in middles:
                out = list(factors)
                out[first], out[middle], out[last] = one.H, M, one
                yield _product(out)


def completed(ops: Iterable[mr.LinearOperator]) -> list[mr.LinearOperator]:
    """``ops`` and what is missing among them."""
    ops = list(ops)
    seen = {form(op, even=True)[0] for op in ops}
    for op in list(ops):
        for new in variants(op):
            text = form(new, even=True)[0]
            if text not in seen:
                seen.add(text)
                ops.append(new)
    return ops
