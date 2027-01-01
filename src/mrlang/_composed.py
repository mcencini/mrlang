"""Products without a kernel of their own, as passes put together when they are planned.

The passes and the arrays between them are found by ``runtime/common/compose.h`` and run
by ``runtime/cuda/lines/any.cu``.  This module only says what the factors are.
"""

from __future__ import annotations

import copy
import ctypes
import functools
import itertools
import math
import os
import threading
import types
import weakref
from collections.abc import Sequence
from itertools import pairwise

import torch

from . import _call, _counts, _runtime, _stream
from ._linop import (
    FFT,
    Blend,
    Later,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    Ramp,
    RealPart,
    _Adjoint,
    _once,
    as_given,
    bare,
    refilled,
)

#: ``Factor::Kind`` of compose.h.
WEIGHTS, MATRIX, TRANSFORM, RESIZE, REAL, VIEW = range(6)
ORDER, SCALE, TERMS, END, ROLL, GATHER, RAMP = range(6, 13)
CENTRED, CORNER, PACKED, BLENDED, CHANGES, GATHERS, EXPANDED, FIRST, CALLED = (
    1 << k for k in range(9)
)
#: ``Number`` of compose.h.
NUMBERS = {torch.complex64: 0, torch.float32: 2, torch.bfloat16: 3}
PAIRS = 4
WORDS = 44  # of a factor
#: Maps kept as k-space kernels are made whole for passes up to this many bytes.
WHOLE_MAPS = 32 * 2**20
#: Where transforms take tables, and only of places with so many values each: the list
#: has 4 bytes a place, which is then at most a 32nd of an image.
BESIDE, BEHIND = {"cuda"}, 16


def _eight(n) -> list[int]:
    return [int(k) for k in n] + [0] * (8 - len(n))


def _record(
    kind, adjoint, ishape, oshape, *, flags=0, weights=None, axis=0, axes=(), value=0j
) -> list[int]:
    """A factor's 44 words; ``weights``: the address, their kind and strides."""
    address, number, strides = weights or (0, 0, ())
    words = [kind, int(adjoint), flags, number, address]
    words += [len(ishape), *_eight(ishape), len(oshape), *_eight(oshape)]
    words += [*strides, *[0] * (10 - len(strides)), axis, *_eight(axes)]
    parts = (ctypes.c_double * 2)(value.real, value.imag)
    return words + list(ctypes.cast(parts, ctypes.POINTER(ctypes.c_int64))[:2])


def _laid(w: torch.Tensor, shape, pairs: bool = False) -> tuple[int, int, list[int]]:
    """Weights along ``shape``: address, kind, entries from one to the next."""
    if pairs:
        strides = [s // 2 for s in w.expand(*shape, 2).stride()[:-1]]
        return w.data_ptr(), PAIRS, strides
    given = w.expand(shape)
    strides = [0 if n == 1 else s for n, s in zip(shape, given.stride(), strict=True)]
    return w.data_ptr(), NUMBERS[w.dtype], strides


def _alike(f: LinearOperator, w: torch.Tensor, first: int = 0) -> torch.Tensor:
    """A pattern, another real function or a matrix, whose own axes are the ``first``
    ones, with one entry along every axis where all are the same: the transforms there
    and back along it undo each other.  Not one that is written into between runs."""
    if (w.is_complex() and not first) or w.requires_grad or refilled(f):
        return w
    from ._choices import _level

    for axis in range(first, w.dim()):
        n, one = w.shape[axis], w.narrow(axis, 0, 1)
        if n > 1 and torch.equal(w.narrow(axis, n - 1, 1), one):
            lines = w.movedim(axis, -1)
            w = one if _level(lines if w.dim() > 1 else lines[None]) else w
    return w


def _told(
    w: torch.Tensor, shape, held: list, pairs: bool = False
) -> tuple[int, int, list[int]]:
    """Weights on ``meta``, whose array is told with every run (``Composed.given``): in
    place of an address their number (``TOLD`` of compose.h)."""
    held.append(w)
    which = sum(isinstance(t, torch.Tensor) and t.is_meta for t in held)
    return which << 58, *_laid(w, shape, pairs)[1:]


def _there(w, device) -> bool:
    """Whether the weights lie in memory on ``device``: what a transform of
    ``torch.func`` follows has no address."""
    if not isinstance(w, torch.Tensor) or w.device.type != device.type:
        return False
    if device.index not in (None, w.device.index):
        return False
    return not torch._C._functorch.is_functorch_wrapped_tensor(w)


def _records(f: LinearOperator, device, held: list) -> list[list[int]] | None:
    """What compose.h is told of ``f``, in the order of application; None for a factor
    it does not know.  ``held``: the arrays that must live as long."""
    from ._algebra import Identity, _Block, _Scale
    from ._coils import Served
    from ._lattice import Fold
    from ._nufft import NUFFT
    from ._sampled import Sampled
    from ._shape import Permute, Reshape, Roll

    adjoint = False
    while isinstance(f, _Adjoint):
        f, adjoint = f.op, not adjoint
    if isinstance(f, FFT) and f._forward is not None:
        f, adjoint = f._forward, not adjoint
    if type(f) is _Block:
        return _beside(f._reversed() if adjoint else f, device, held)
    shapes = f.ishape, f.oshape
    if max(map(len, shapes)) > 8:
        return None
    if type(f) is Served:  # an axis of its own for the images that share a map
        w = as_given(f)
        if not _there(w, device):
            return None
        coils, sets = w.shape[:2]
        spatial = f.ishape[1:]
        inner = (sets, f.rank, *spatial)
        held.append(w)
        weights = _laid(w.unsqueeze(2), (coils, *inner), f.pairs)
        return [_record(WEIGHTS, adjoint, inner, (coils, *inner), weights=weights)]
    if (one := getattr(f, "_inflated_bytes", 0)) and not _whole(
        f.oshape[0], one, device
    ):
        return _expanded(f, device, held, adjoint)
    # Maps made anew for every slab, on a processor always in the same array.
    made = hasattr(f, "_inflate") and device.type != "cpu"
    if isinstance(f, Multiply) and not (f._each or f._rounded or made):
        w = as_given(f)
        if w.is_meta:
            told = _told(w, f.oshape, held, f.pairs)
            steps = [_record(WEIGHTS, adjoint, *shapes, weights=told)]
            if (volume := getattr(f, "times", None)) is not None:
                image, told = (f.ishape, f.ishape), _told(volume, f.ishape, held)
                beside = _record(WEIGHTS, adjoint, *image, weights=told)
                steps.insert(len(steps) if adjoint else 0, beside)
            return steps
        if not _there(w, device):
            return None
        if not f.pairs and w.dtype not in NUMBERS:
            return None
        held.append(_once(w))
        w = w if f.pairs else _alike(f, w)
        weights = _laid(w, f.oshape, f.pairs)
        steps = [_record(WEIGHTS, adjoint, *shapes, weights=weights)]
        # A volume that multiplies every coil beside its map (`_layout._Placed`).
        if (volume := getattr(f, "times", None)) is not None:
            if volume.dtype not in NUMBERS or not _there(volume, device):
                return None
            held.append(volume)
            image = f.ishape, f.ishape
            weights = _laid(volume, f.ishape)
            steps.insert(
                len(steps) if adjoint else 0,
                _record(WEIGHTS, adjoint, *image, weights=weights),
            )
        return steps
    if type(f) is Mix:
        w, first = as_given(f), 1 if f.packed else 2
        if w.is_meta and w.dim() == 2 and w.dtype in NUMBERS:
            told = _told(w, w.shape, held)
            given = {"weights": told, "axis": f.axis}
            return [_record(MATRIX, adjoint, *shapes, **given)]
        if not _there(w, device):
            return None
        if w.dtype not in NUMBERS:
            return None
        behind = f.ishape[f.axis + 1 :]
        lead = w.shape[:first]
        if f.places is not None:  # kept where it is not zero
            return _kept(f, w, device, held)
        full = w.reshape(
            *lead, *[1] * (len(behind) + first - w.dim()), *w.shape[first:]
        )
        full = _alike(f, full, first)
        held.append(full)
        address, number, strides = _laid(full, (*lead, *behind))
        # An entry of a triangle is found from its number alone.
        strides = [strides[0], 0, *strides[1:]] if f.packed else strides
        flags = PACKED if f.packed else 0
        weights = address, number, strides
        given = {"flags": flags, "weights": weights, "axis": f.axis}
        return [_record(MATRIX, adjoint, *shapes, **given)]
    if type(f) is Blend:
        return _blended(f, adjoint, device, held)
    if type(f) is FFT:
        axes = [int(a in f.axes) for a in range(len(f.ishape))]
        if f._even():
            flags = CENTRED if f.centered else 0
            return [_record(TRANSFORM, adjoint, *shapes, flags=flags, axes=axes)]
        around = f._phases(device)  # any sizes: weights on both sides
        held.extend(around)
        steps = [
            _record(WEIGHTS, adjoint, *shapes, weights=_laid(w, f.oshape))
            for w in around
        ]
        steps.insert(1, _record(TRANSFORM, adjoint, *shapes, axes=axes))
        return steps[::-1] if adjoint else steps
    if isinstance(f, Ramp):
        rows = sum(len(_rows(g)) for g in held if isinstance(g, Ramp))
        held.append(f)  # what it moves by is told with every run
        step = [int(f.numbers.dim() == 2)]
        given = {"weights": (0, rows, step), "axis": f.axis}
        if f.by is not None:  # the row of the change is the next, or that of the sums
            given["flags"] = GATHERS if f.gathers else CHANGES
            given["axes"] = [f.row if f.gathers else rows + 1]
        return [_record(RAMP, adjoint, *shapes, **given)]
    if type(f) is Pad and not (f.wraps and not f.corner):
        return [_record(RESIZE, adjoint, *shapes, flags=CORNER if f.corner else 0)]
    if type(f) is RealPart:
        steps = [_record(REAL, adjoint, *shapes, axis=f.count)]
        if f.scale is not None:
            if not _there(f.scale, device):
                return None
            held.append(f.scale)
            given = {"weights": _laid(f.scale, f.oshape), "axis": f.count}
            given["flags"] = FIRST if f.count != f.ishape[0] else 0
            steps.append(_record(WEIGHTS, adjoint, *shapes, **given))
        return steps[::-1] if adjoint else steps
    if type(f) in (Reshape, Identity):
        return [_record(VIEW, adjoint, *shapes)]
    if type(f) is Permute:
        if adjoint:
            return _records(f._reversed(), device, held)
        return [_record(ORDER, False, *shapes, axes=f.order)]
    if type(f) is Roll and f.mode == "wrap":
        rolled = _record(ROLL, adjoint, *shapes, axis=f.axis)
        rolled[3] = f.shift
        return [rolled]
    if type(f) is Sampled:
        return _gathered(f, device, held, adjoint)
    if type(f) is NUFFT:
        return _off_grid(f, device, held, adjoint)
    if type(f) is Fold:
        return _folded(f, device, held, adjoint)
    if type(f) is _Scale:
        value = f.value.conjugate() if adjoint else f.value
        return [_scaled(value, f.oshape, device, held)]
    return None


def _rows(ramp: Ramp) -> torch.Tensor:
    rows = ramp.numbers.reshape(-1, 3)
    if ramp.by is None or ramp.gathers:
        return rows
    return torch.cat([rows, ramp.by.reshape(-1, 3).to(rows)])


def _kept(f, w, device, held: list) -> list[list[int]] | None:
    """A packed matrix read through a table of places: the table's strides behind it."""
    if not _there(f.places, device):
        return None
    shape = f.ishape[f.axis + 1 :]
    places, line = f.places, 0
    if f.runs:  # two numbers for a line: no step along it
        places, line = places[..., :1], shape[-1]
    w = w if w.stride(1) == 1 or w.shape[1] < 2 else w.contiguous()
    held += [w, f.places]
    around = places.expand(*shape[:-1], 1) if f.runs else places.expand(shape)
    steps = zip(around.shape, around.stride(), strict=True)
    strides = [0 if n == 1 else s for n, s in steps]
    given = w.data_ptr(), NUMBERS[w.dtype], [w.stride(0), 0, *strides]
    table = f.places.data_ptr(), line
    return [
        _record(
            MATRIX,
            False,
            f.ishape,
            f.oshape,
            flags=PACKED,
            weights=given,
            axis=f.axis,
            axes=table,
        )
    ]


def _blended(f, adjoint: bool, device, held: list) -> list[list[int]] | None:
    """The matrices that all places share, and the weights of a place behind them."""
    given = f.weights if f.field is None else f.field
    if not (_there(given, device) and _there(f.matrices, device)):
        return None
    adjoint ^= f.adjoint
    shapes = (f.oshape, f.ishape) if f.adjoint else (f.ishape, f.oshape)
    behind = f.ishape[f.axis + 1 :]
    count, columns, rows = f.matrices.shape
    lead = () if f.field is not None else (count,)
    trail = given.shape[len(lead) :]
    full = given.reshape(*lead, *[1] * (len(behind) - len(trail)), *trail)
    if lead and full.stride(0) == 0:  # which would say that it is a field
        full = full.contiguous()
    held += [full, f.matrices]
    address, number, strides = _laid(full, (*lead, *behind))
    # A field has no step from the weights of a matrix to those of the next.
    step = full.stride(0) if lead else 0
    table = address, 0, count, rows * columns, step, number
    weights = f.matrices.data_ptr(), 0, [1, rows, *strides[len(lead) :]]
    value = complex(f.first, 1 / f.step)
    given = {"flags": BLENDED, "weights": weights, "axis": f.axis}
    given |= {"axes": table, "value": value}
    return [_record(MATRIX, adjoint, *shapes, **given)]


def _whole(coils: int, one: int, device) -> bool:
    """Whether maps kept as kernels, of ``one`` bytes a coil, may be made for all
    coils at once: few bytes, and nobody asked for fewer coils at a time."""
    slab = _stream._SETTINGS.get().slab
    return _call.extension().whole_maps(
        coils, one, -1 if slab is None else slab, WHOLE_MAPS, _stream.available, device
    )


def _expanded(f, device, held: list, adjoint: bool) -> list[list[int]] | None:
    """Maps that the passes make where they read or write the image, of the kernels of
    ``CoilKernels`` and a matrix along each axis, and their scale as weights."""
    from ._coils import CoilKernels, Made

    if type(f) is not CoilKernels or len(f.spatial) > 3:
        return None
    made, back = Made(f), len(f.spatial)
    kernels = made.kernels
    if not _there(kernels, device):
        return None
    held += [kernels, *made.by]
    by = [0] * (3 - back) + [m.data_ptr() for m in made.by]
    sizes = [1] * (3 - back) + list(kernels.shape[-back:])
    # A step along the places says that all are different.
    each, places = math.prod(kernels.shape[-back:]), [0] * back
    step = 1
    for a in reversed(range(back)):
        places[a], step = step, step * f.spatial[a]
    strides = [each, *[0] * (len(f.oshape) - 1 - back), *places]
    given = {"flags": EXPANDED, "weights": (kernels.data_ptr(), 0, strides)}
    out = [_record(WEIGHTS, adjoint, f.ishape, f.oshape, **given, axes=[*by, *sizes])]
    if f.scale is not None:
        scale = f._scale_on(device)
        held.append(scale)
        weights = _laid(scale, f.ishape)
        out.append(_record(WEIGHTS, adjoint, f.ishape, f.ishape, weights=weights))
    return out if adjoint else out[::-1]


def _reads(table, f, device, held: list, places: int, behind: int) -> list[int]:
    """The words of a table of places about those that are read (`Factor::GATHER`), of
    ``places`` with ``behind`` values each."""
    _, reached, start, entries = table
    most = int((start[1:] - start[:-1]).max()) if len(reached) else 0
    at = [t.data_ptr() for t in (reached, start, entries)]
    return [
        *(*at, len(reached), most, len(entries)),
        _begins(reached, start, f, device, held, places, behind),
    ]


def _begins(reached, start, f, device, held: list, places: int, behind: int) -> int:
    """Where the entries of every place begin, for a transform on a card that stores or
    loads them itself where not all places have some.  0: all have, or that is not for
    this device or this table."""
    if device.type not in BESIDE or behind < BEHIND or len(reached) in (0, places):
        return 0
    made = f.__dict__.setdefault("_begins", {})
    if device not in made:
        many = reached.new_zeros(places + 1)
        many[reached.long() + 1] = start[1:] - start[:-1]
        made[device] = many.cumsum(0, dtype=torch.int32)
    held.append(made[device])
    return made[device].data_ptr()


#: Of the bytes of the samples, this part at most goes to a list of their zeros.
ZEROS_LISTED = 1 / 16


def _others(f, table, device, line: int, samples: int, held: list) -> list[int]:
    """Two more such words: the samples that no place goes to, shared out among the
    places, for who writes the zeros with the samples; none where every sample has a
    place, and where the list is long beside all ``samples`` of all images.  ``line``:
    of the table's samples, so many follow each other in the memory."""
    place, reached, start, entries = table
    left, many = place.numel() - len(entries), len(reached)
    if device.type not in BESIDE or not left or not many:
        return [0, 0]
    kept = f.__dict__.setdefault("_zeros", {})
    if place.device not in kept:
        kept[place.device] = _shared_out(table, line)
    zeros = kept[place.device]
    if 4 * zeros.numel() > ZEROS_LISTED * 8 * samples:
        return [0, 0]
    held.append(zeros)
    return [zeros.data_ptr(), zeros.numel() // many]


def _shared_out(table, line: int) -> torch.Tensor:
    """The samples of no place, a row for each place with -1 behind the last.  One goes
    with the sample before it in its line, and in a line without any with that of the
    line before: so a block writes whole stretches of the memory.  Where that leaves a
    place more than twice its share, they go evenly, in order."""
    place, reached, start, entries = table
    device, many = place.device, len(reached)
    some = (place >= 0).reshape(-1, line)
    at = torch.arange(line, device=device).expand_as(some)
    before = torch.where(some, at, -1).cummax(1).values
    before = torch.where(before < 0, some.int().argmax(1, keepdim=True), before)
    full = some.any(1)
    rows = torch.arange(len(some), device=device)
    of = torch.where(full, rows, -1).cummax(0).values
    of = torch.where(of < 0, full.int().argmax(), of)
    zeros = (~some).reshape(-1).nonzero()[:, 0]
    y, x = of[zeros // line], zeros % line
    owner = torch.searchsorted(reached, place[y * line + before[y, x]])
    counts = torch.bincount(owner, minlength=many)
    each = -(-len(zeros) // many)
    if int(counts.max()) > 2 * each:
        rank = torch.argsort(entries[start[:-1].long()])
        owner = rank[torch.arange(len(zeros), device=device) // each]
        counts = torch.bincount(owner, minlength=many)
    each = int(counts.max())
    order = torch.argsort(owner, stable=True)
    first = counts.cumsum(0) - counts
    nth = torch.arange(len(zeros), device=device) - first[owner[order]]
    out = torch.full((many * each,), -1, dtype=torch.int32, device=device)
    out[owner[order] * each + nth] = zeros[order].to(torch.int32)
    return out


def _folded(f, device, held: list, adjoint: bool) -> list[list[int]] | None:
    """Places that fall on each other: the adjoint reads for every long place the short
    one it falls on, as samples are read from a grid, and turns it by its phase."""
    tables = f.__dict__.setdefault("_places", {})
    if device not in tables:
        k, short = f.onto.shape[-1], f.oshape[f.axis :][: f.onto.shape[-1]]
        place = f.onto[..., 0].to(torch.int64)
        if k == 2:
            place = place * short[1] + f.onto[..., 1]
        place = place.masked_fill(f.onto[..., 0] < 0, -1).reshape(-1)
        order = torch.argsort(place, stable=True)[int((place < 0).sum()) :]
        reached, counts = torch.unique_consecutive(place[order], return_counts=True)
        start = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        table = place, reached, start, order
        tables[device] = tuple(t.to(device, torch.int32) for t in table)
    if 0 in tables[device][3].shape or not _there(f.phases, device):
        return None
    k, table = f.onto.shape[-1], tables[device]
    held += [*table, f.phases]
    size = math.prod(f.oshape[f.axis :][:k]), math.prod(f.oshape[f.axis + k :])
    words = [
        *_reads(table, f, device, held, *size),
        *_others(f, table, device, f.onto.shape[k - 1], math.prod(f.ishape), held),
    ]
    given = table[0].data_ptr(), k, words
    behind = [1] * (len(f.ishape) - f.axis - k)
    phases = f.phases.reshape(*f.phases.shape, *behind)
    weights = _laid(phases, f.ishape)
    out = [
        _record(WEIGHTS, adjoint, f.ishape, f.ishape, weights=weights),
        _record(GATHER, not adjoint, f.oshape, f.ishape, weights=given, axis=f.axis),
    ]
    return out[::-1] if adjoint else out


def _sorts(f) -> bool:
    """Whether these are samples off the grid that a card keeps in order."""
    points = getattr(f, "_points", None)
    return points is not None and points.kind == "cuda"


def _off_grid(f, device, held: list, adjoint: bool) -> list[list[int]] | None:
    """Samples off the grid: the image over the kernel's transform, filled up with zeros
    to a finer grid and transformed, an axis after the other, and only then what is no
    other factor, reading the samples from there (``Factor::GATHER``, ``CALLED``).  Then
    a basis as in ``_gathered``, and the weights of the samples."""
    from ._autograd import live
    from ._gridded import correction

    adjoint ^= f.adjoint
    if (
        live(f)
        or f._points.kind != device.type
        or not f._points.count
        or f._points.centred() is None
    ):
        return None
    count, basis, made = f._points.count, f.basis, f.samples or (1,)
    if len(made) > 3:  # all in one, or the parts that a basis has, and what is in them
        parts = 1 if basis is None else math.prod(basis.shape[1:])
        made = (parts, count // parts)
    some = () if basis is None else (basis.shape[0],)
    lead, front = (*f.batch, *some), len(f.batch) + len(some)
    axes = max(len(f.spatial), len(made))
    if front + axes > 7:
        return None
    points = f._points.centred()
    made = (*[1] * (axes - len(made)), *made)
    ones = [1] * (axes - len(f.spatial))
    small, fine = (*lead, *ones, *f.spatial), (*lead, *ones, *points.fine)
    scale = f._scale if f.weights is None else 1.0
    around = correction(points.kernel, f.spatial, points.fine, scale)
    out = [_record(RESIZE, adjoint, small, fine)]
    for behind, line in zip(range(len(around))[::-1], around, strict=True):
        # On the whole grid, of which only the part of the image is read.
        a = len(fine) - 1 - behind
        whole, at = line.new_zeros(fine[a]), fine[a] // 2 - len(line) // 2
        whole[at : at + len(line)] = line
        held.append(whole.reshape(-1, *[1] * behind))
        weights = _laid(held[-1], fine)
        out.append(_record(WEIGHTS, adjoint, fine, fine, weights=weights))
        along = [int(b == a) for b in range(len(fine))]
        given = {"flags": CENTRED, "axes": along}
        out.append(_record(TRANSFORM, adjoint, fine, fine, **given))
    held += [f, points]
    given = {"flags": CALLED, "weights": (ctypes.addressof(points.told), axes, [])}
    shapes, shape = (fine, (*lead, *made)), (*f.batch, *made)
    out.append(_record(GATHER, adjoint, *shapes, **given, axis=front))
    if basis is not None:
        each = basis.detach().resolve_conj()
        if len(f.samples) <= 3:
            each = each.reshape(*some, *[1] * (axes - len(f.samples)), *each.shape[1:])
            each = each.reshape(*each.shape, *[1] * (axes + 1 - each.dim()))
        else:
            each = each.reshape(*some, *[1] * (axes - 2), -1, 1)
        if device.type == "cuda":  # what reads the samples puts it on itself
            each = each.to(torch.complex64)
        held.append(each.reshape(*some, *[1] * len(f.batch), *each.shape[1:]))
        _basis(out, held, adjoint, len(f.batch), shape)
    if f.weights is not None:
        held.append(f.weights.reshape(made))
        weights = _laid(held[-1], shape)
        out.append(_record(WEIGHTS, adjoint, shape, shape, weights=weights))
    return out[::-1] if adjoint else out


def _basis(out: list, held: list, adjoint: bool, batch: int, shape) -> None:
    """The sum over coefficients, which lie behind ``batch`` axes, each times the last
    of ``held``: its basis, with that axis in front of ``shape``."""
    some = held[-1].shape[:1]
    turned, images = (*some, *shape), (*shape[:batch], *some, *shape[batch:])
    first = (batch, *range(batch), *range(batch + 1, len(images)))
    if adjoint:
        order = sorted(range(len(first)), key=first.__getitem__)
        out.append(_record(ORDER, False, turned, images, axes=order))
    else:
        out.append(_record(ORDER, False, images, turned, axes=first))
    # The other way about the numbers would be conjugates: they are said to be, but are
    # not.
    at, number, strides = _laid(held[-1], turned)
    weights = at, 1 if number == 0 else number, strides
    out.append(_record(WEIGHTS, not adjoint, shape, turned, weights=weights))


def _gathered(f, device, held: list, adjoint: bool) -> list[list[int]] | None:
    """Samples from places of the grid: the frames of the table and what is in them lie
    on two of its axes, or all on one.  A basis is a weight for every coefficient, and
    the coefficients add up."""
    from ._autograd import live

    adjoint ^= f.adjoint
    back = len(f.rest)
    if live(f) or not 1 <= f.d + back <= 3 or 0 in (*f.ishape, *f.oshape):
        return None
    *table, w, basis = f._here(device)
    place = table[0]
    if place.dtype != torch.int32 or not all(_there(t, device) for t in table):
        return None
    count, batch = place.numel(), f.batch
    frames = 1 if basis is None else f._entries[0]
    # The frames lie on an axis of their own where there is one left.
    axes = max(f.d, 2) if frames > 1 and back < 2 else f.d
    laid = f._entries
    if len(laid) != axes:
        laid = (*[1] * (axes - 2), frames, count // frames)
        laid = laid if axes > 1 else (count,)
    made = (*laid, *f.rest)
    spatial = (*[1] * (axes - f.d), *f.spatial)
    some = () if basis is None else (basis.shape[1],)
    front = len(batch) + len(some)
    if front + len(made) + 1 > 8:
        return None
    held += table
    shapes = (*batch, *some, *spatial), (*batch, *some, *made)
    size = math.prod(f.spatial[: f.d]), math.prod(f.rest)
    given = (
        place.data_ptr(),
        axes,
        [
            *_reads(table, f, device, held, *size),
            *_others(f, table, device, laid[-1], math.prod(shapes[1]), held),
        ],
    )
    out = [_record(GATHER, adjoint, *shapes, weights=given, axis=front)]
    ones, shape = [1] * back, (*batch, *made)
    if basis is not None:
        each = basis.T.resolve_conj()
        if axes == 1:
            each = each[:, :, None].expand(-1, -1, count // frames)
            each = each.reshape(*some, *[1] * len(batch), count, *ones)
        else:
            at = 0 if laid == f._entries else axes - 2  # the axis of the frames
            lead = [1] * (len(batch) + at)
            each = each.reshape(*some, *lead, frames, *[1] * (axes - 1 - at), *ones)
        held.append(each.contiguous())
        _basis(out, held, adjoint, len(batch), shape)
    if w is not None:
        w = w.reshape(*laid, *ones)
        held.append(w)
        out.append(_record(WEIGHTS, adjoint, shape, shape, weights=_laid(w, shape)))
    return out[::-1] if adjoint else out


def _scaled(value, shape, device, held: list, alone: bool = True) -> list[int]:
    """A number.  A complex one does not pass the real part of an image, nor one of a
    single term (not ``alone``) the sum: a weight like any other."""
    if isinstance(value, float) and alone:
        return _record(SCALE, False, shape, shape, value=complex(value))
    w = torch.full((1,) * len(shape), value, dtype=torch.complex64, device=device)
    held.append(w)
    return _record(WEIGHTS, False, shape, shape, weights=_laid(w, shape))


def _beside(f, device, held: list) -> list[list[int]] | None:
    """Operators beside each other: what is told of each, one after the other."""
    if max(len(f.ishape), len(f.oshape)) > 8:
        return None
    ends = [-1 if a is None else a for a in (f.iaxis, f.oaxis)]
    first = _record(TERMS, False, f.ishape, f.oshape, axis=ends[0], axes=ends[1:])
    first[3] = len(f.terms)
    out = [first]
    alone = len({a for a, _ in f.terms}) == 1
    for a, term in f.terms:
        for g in reversed(term._factors()):
            found = None if g is f else _records(g, device, held)
            if found is None:
                return None
            out += found
        if a != 1:
            out.append(_scaled(a, term.oshape, device, held, alone))
        out.append(_record(END, False, (), ()))
    return out


#: What the passes answer where there is no memory to work in.
NO_ROOM = 2


def _library(device: torch.device):
    lib = _runtime.lines() if device.type == "cuda" else _runtime.cpu_lines()
    return None if lib is None else _entries(lib)


def _entries(lib):
    if not hasattr(lib, "mrlang_lines_any"):
        return None
    lib.mrlang_lines_any.restype = ctypes.c_void_p
    lib.mrlang_lines_any_run.argtypes = [*[ctypes.c_void_p] * 3, ctypes.c_int]
    lib.mrlang_lines_any_drop.argtypes = [ctypes.c_void_p]
    place, count = ctypes.c_void_p, ctypes.c_int64
    given = [place, place, count, place, count, ctypes.c_int]
    lib.mrlang_lines_any_given.argtypes = given
    lib.mrlang_lines_any_given.restype = None
    lib.mrlang_lines_any_images.argtypes = [*[place] * 4, count, place]
    lib.mrlang_lines_any_drop.restype = None
    lib.mrlang_lines_any_apart.argtypes = [place, place]
    if hasattr(lib, "mrlang_lines_any_cut"):
        lib.mrlang_lines_any_cut.argtypes = [place] * 8
        lib.mrlang_lines_any_cut.restype = place
    if hasattr(lib, "mrlang_lines_any_few_v2"):
        lib.mrlang_lines_any_few_v2.argtypes = [place, *[count] * 3, *[place] * 2]
        lib.mrlang_lines_any_few_v2.restype = place
        lib.mrlang_lines_any_at_v2.argtypes = [place, count, place, count]
    if hasattr(lib, "mrlang_lines_any_rest"):
        lib.mrlang_lines_any_rest.argtypes = [place]
        lib.mrlang_lines_any_rest.restype = None
    return lib


def _retain(tensors):
    """Record the consuming stream before submitting borrowed addresses."""
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            tensor.record_stream(torch.cuda.current_stream(tensor.device))


class _Passes:
    """The passes in the library, let go with the last handle on their operator."""

    def __init__(self, lib, at: int) -> None:
        self.lib, self.at = lib, at
        # The native plan stores split addresses between bind and launch.
        self.binding = threading.RLock()
        weakref.finalize(self, lib.mrlang_lines_any_drop, at)


class Composed(LinearOperator):
    """``op`` as passes that were put together for it."""

    _native = True
    _into = True  # writes where it is told to
    _adds = True  # or adds to what is there

    def __init__(self, op: LinearOperator, passes, lib, held: list) -> None:
        self.op, self.ishape, self.oshape = bare(op), op.ishape, op.oshape
        self._passes, self._lib, self._held = _Passes(lib, passes[0]), lib, held
        self.parts, self.passes, self.work, self.launches, self.moved = passes[1:]
        #: Samples off the grid that a card sorts again before a run where it has to.
        self._sorts = [f for f in held if _sorts(f)]
        if ramps := [_rows(f) for f in held if isinstance(f, Ramp)]:
            self.given(torch.cat([n.cpu() for n in ramps]))

    def given(self, numbers: torch.Tensor, weights=(), spends: bool = False) -> None:
        """For the runs from now on, without new passes: the ``(ramps, 3)`` numbers of
        the ramps and the arrays that were on ``meta``, in the order they are applied.
        ``spends``: the runs may write over their input."""
        if numbers.ndim != 2 or numbers.shape[1] != 3:
            raise ValueError("each ramp requires three coefficients")
        numbers = numbers.to("cpu", torch.float64).resolve_neg().contiguous()
        _retain(weights)
        at = (ctypes.c_void_p * len(weights))(*(w.data_ptr() for w in weights))
        given = numbers.data_ptr(), len(numbers), at, len(weights), int(spends)
        self._lib.mrlang_lines_any_given(self._passes.at, *given)

    def between(self, load, add, work, found: torch.Tensor | None = None) -> bool:
        """Where every image lies that the runs from now on read, write and keep between
        their passes, for images that do not follow one another.  None: an image of
        zeros, or one that nobody asked for.  ``found``: what pairs of images add their
        sums to, three a row (``_DualRamp.row``).  False where the
        passes keep something else.
        """

        def listed(images):
            if images is None:  # one after the other again
                return None
            at = [None if v is None else v.data_ptr() for v in images]
            return (ctypes.c_void_p * len(at))(*at)

        if load is not None or add is not None:
            # Even a plan that disallows ordinary runs_apart reports its
            # counts here. Native code copies exactly these many pointers.
            many = (ctypes.c_int64 * 2)()
            self._lib.mrlang_lines_any_apart(self._passes.at, many)
            for images, count in zip((load, add), many, strict=True):
                if images is not None and len(images) < count:
                    raise ValueError("short image address table")
                if images is not None:
                    _retain(images)
        _retain((*work, found))
        sums = None if found is None else found.data_ptr()
        given = listed(load), listed(add), listed(work), len(work), sums
        return bool(self._lib.mrlang_lines_any_images(self._passes.at, *given))

    def runs_apart(self, x: torch.Tensor, out: torch.Tensor) -> bool:
        """``out`` from ``x``, of which either may be images that lie apart, such as the
        lines of one shot in every coil's among those of all shots: nothing is copied.
        False, and nothing done, where these passes want them together."""
        if (ends := self._ends_apart(x, out)) is None:
            return False
        with self._passes.binding:
            try:
                if not self.between(*ends, ()):
                    return False
                self._apply_native(ends[0][0], ends[1][0])
            finally:
                self.between(None, None, ())
            return True

    def _ends_apart(self, x: torch.Tensor, out: torch.Tensor) -> list | None:
        """The images of ``x`` and of ``out`` for ``runs_apart``, or None."""
        many = (ctypes.c_int64 * 2)()
        if not self._lib.mrlang_lines_any_apart(self._passes.at, many):
            return None
        ends = []
        for t, n in zip((x, out), many, strict=True):
            if t.is_contiguous():
                ends.append([t.view(-1)[k * (t.numel() // n) :] for k in range(n)])
            elif t.shape[0] == n and t[0].is_contiguous():
                ends.append(list(t))
            else:
                return None
        return ends

    def counted(self) -> list[_counts.Pass] | None:
        """What each launch on a card reads, writes and transforms, and how much of
        the card it keeps busy (runtime/common/score.h).  None: not known."""
        fields = len(_counts.Pass._fields)
        ask = _by_name(self._lib).mrlang_lines_any_counts
        # More than its launches: a launch of zeros is counted by itself.
        many = ask(self._passes.at, None, 0)
        if many < 0:
            return None
        rows = (ctypes.c_double * (fields * max(many, 1)))()
        ask(self._passes.at, rows, many)
        some = [rows[k : k + fields] for k in range(0, many * fields, fields)]
        whole = {"calls": int, "library": bool, "apart": bool, "meanwhile": bool}
        kinds = [whole.get(name, float) for name in _counts.Pass._fields]
        return [
            _counts.Pass(*(kind(v) for kind, v in zip(kinds, row, strict=True)))
            for row in some
        ]

    def seconds(self, machine) -> float | None:
        """The time that takes on ``machine`` (_choices.py), or None: not known."""
        from . import _choices

        passes = self.counted()
        return None if passes is None else _choices.seconds(passes, machine)

    @property
    def _label(self) -> str:
        between = self.work * 8 / 2**20
        return (
            f"{self.passes} passes put together for it, {between:.1f} MiB between them"
        )

    def _factors(self) -> list[LinearOperator]:
        return [self]

    def _reversed(self) -> LinearOperator:
        return self.op._reversed()

    def _name(self) -> str:
        return self.op._name()

    @property
    def called(self):
        """On a processor the passes are a line kernel to their callers: a function, its
        numbers with blanks for the arrays, and where the output's begin."""
        call = getattr(self._lib, "mrlang_lines_any_call", None)
        return None if call is None else (call, [0, 0, self._passes.at, 0, 0], 3)

    @property
    def in_loop(self):
        """On a card: what the loop of a solver starts without coming back to Python
        (``_runtime._Lines``), and as in ``called`` its numbers and the output's place.
        """
        step = getattr(self._lib, "mrlang_lines_any_step", None)
        if step is None or self._sorts:
            return None
        if "loop" not in self._kept:
            self._kept["loop"] = _runtime._lines_of([(self._lib, step)])
        return self._kept["loop"], [0, 0, self._passes.at, 0, 0], 3

    def by_places(self):
        """``called`` for a product in which every place along the first axis of the
        image is a problem of its own, as along the readout: what one place more
        changes in each number (``_native.Step.moves``), and the maps that lie in
        another order, which the solver brings into this one.  None: not apart."""
        if "places" not in self._kept:
            self._kept["places"] = _by_places(self)
        return self._kept["places"]

    def launch_of(self, device: torch.device):
        """The passes as ``_call.launch`` packs kernels: a call without the planner.
        Without it a call took 50 to 80 us more on an A40's machine (issue 412)."""
        if _call.extension() is None or self._sorts:
            return None
        if "launch" not in self._kept and self.called is None:  # a card's
            given = self._lib, self._passes, self.ishape, self.oshape, device
            self._kept["launch"] = _call.passes_launch(*given, owners=self._owners())
        if "launch" not in self._kept:
            fn, words, slot = self.called
            kernel = types.SimpleNamespace(line=fn, plain=None)
            steps = [(kernel, words, slot, self.oshape)]
            made = _call.launch(
                steps, self.ishape, torch.complex64, device, bindings=(self._passes,)
            )
            self._kept["launch"] = made
        return self._kept["launch"]

    def _apply_native(
        self, x: torch.Tensor, out: torch.Tensor | None = None, add: bool = False
    ) -> torch.Tensor:
        with self._passes.binding:
            return self._submit(x, out, add)

    def _owners(self):
        # A Few borrows the arrays of its whole plan. Store only tensors in
        # cached launch callbacks, never a cycle back to the operator.
        for weight in self._held:
            if isinstance(weight, Composed):
                yield from weight._owners()
            elif isinstance(weight, torch.Tensor) and weight.is_cuda:
                yield weight

    def _record_stream(self, stream):
        for weight in self._owners():
            weight.record_stream(stream)

    def _submit(self, x, out, add):
        x = x.contiguous()
        if out is None:
            out = torch.empty(self.oshape, dtype=x.dtype, device=x.device)
        if x.is_cuda:
            _retain((x, out))
            self._record_stream(torch.cuda.current_stream(x.device))
        given = self._passes.at, x.data_ptr(), out.data_ptr(), int(add)
        if x.is_cuda:
            stream = torch.cuda.current_stream(x.device).cuda_stream
            self._lib.mrlang_lines_stream(stream)
            for f in self._sorts:
                f._take_turn()
                f._points.ready(stream)
            if _runtime.passes_end(self._lib):
                _runtime.LINE_CALLS["fused"] += 1  # the one kernel that runs
        else:
            _runtime.LINE_CALLS["fused"] += 1
        code = self._lib.mrlang_lines_any_run(*given)
        if code == NO_ROOM and x.is_cuda:  # what PyTorch and other kernels hold idle
            _runtime._give_back()
            _runtime.passes_end(self._lib)
            code = self._lib.mrlang_lines_any_run(*given)
        if code:
            raise RuntimeError(f"the passes of {self.op!r} did not run ({code})")
        return out


class Few(Composed):
    """The passes for ``size`` neighbours along ``axis`` of the image, where no factor
    of ``whole`` looks from one to another: those from ``at(first)`` on.  On a card the
    axes stay as they are; a processor has the places in front, and goes through one
    after the other, whose weights are packed by ``at``.  One of them goes without its
    axis."""

    _made_of_others = True  # its adjoint may be itself

    def __init__(self, whole: Composed, axis, size: int, passes, device, most) -> None:
        rest, some = list(whole.ishape), (size,) if size > 1 else ()
        del rest[axis]
        #: Where the places are in its images.
        self.axis = 0 if hasattr(whole._lib, "mrlang_lines_any_row") else axis
        shape = *rest[: self.axis], *some, *rest[self.axis :]
        self.op, self.ishape, self.oshape = whole.op, shape, shape
        self._passes, self._lib = passes[0], whole._lib
        self._held, self._size = [whole], size
        self._sorts = whole._sorts
        self._along, self._device, self._first = axis, device, 0
        self._most = most
        self._refilled = True  # what is found out about it holds for these places alone
        self.parts, self.passes, self.work, self.launches, self.moved = passes[1:]

    def at(self, first: int, others: Sequence[Few] = ()) -> Few:
        """``others``: of the same places already, whose weights are read and not packed
        again where they are those of these passes too.  They outlive this one."""
        there = (ctypes.c_void_p * len(others))(*(o._passes.at for o in others))
        self._lib.mrlang_lines_any_at_v2(self._passes.at, first, there, len(others))
        self._first = first
        if (back := self._kept.get("H")) is not None:
            back.at(first)
        return self

    def _own_adjoint(self) -> bool:
        return self.op.H is self.op

    def _reversed(self) -> LinearOperator:
        """That of the same places, and of others when this is told of others."""
        back = composed(self.op.H, self._device)
        made = None
        if isinstance(back, Composed):
            made = few(back, self._along, self._size, self._device, self._most)
        if made is None:
            raise NotImplementedError(f"the adjoint of some places of {self.op!r}")
        return made.at(self._first)

    @property
    def called(self):
        call = getattr(self._lib, "mrlang_lines_any_row", None)
        words = [0, 0, 0, 0, self._size, self._passes.at, 0]
        return None if call is None else (call, words, 2)

    def by_places(self):
        from ._native import MAX_RANK, PLACES

        if self._size < 2 or not self.called or len(self.ishape) > MAX_RANK:
            return None
        each = 8 * math.prod(self.ishape[1:])
        return *self.called, [*[each] * 4, PLACES, 0, 1], None, None


def few(passes: Composed, axis: int, size: int, device, most: int = 0) -> Few | None:
    """The rule is runtime/common/cut.h.  The passes wait for the next solve, as putting
    them together takes as long as some of its steps; what they packed does not.  Maps
    that are made are made once for all runs on the same places where they take no more
    than ``most`` bytes, and in every run otherwise."""
    lib, idle = passes._lib, passes._kept.setdefault("few", {})
    ask = getattr(lib, "mrlang_lines_any_few_v2", None)
    if ask is None or passes.oshape != passes.ishape:
        return None
    made = idle.pop((axis, size, most), None)  # nobody else's meanwhile
    if made is None:
        found, why = (ctypes.c_int64 * 5)(), ctypes.c_char_p()
        at = ask(passes._passes.at, axis, size, most, found, ctypes.byref(why))
        if not at:
            return None
        made = _Passes(lib, at), *found
    some = Few(passes, axis, size, made, device, most)
    weakref.finalize(some, _rest, idle, (axis, size, most), made).atexit = False
    return some if some.called else some.at(0)  # a card packs nothing


def _rest(idle: dict, key: tuple, made: tuple) -> None:
    if (rest := getattr(made[0].lib, "mrlang_lines_any_rest", None)) is not None:
        rest(made[0].at)
    idle[key] = made


#: As many arrays may move with a place (``MRLANG_ANY_MOVES`` of any.cu).
MOVES = 6


def _brought(op: LinearOperator, rank: int):
    """The maps of ``op`` that lie in another order (``_linop.Scattered``), which a
    solver brings together for every place, and what multiplies them there; False where
    they cannot be."""
    from ._linop import Scattered

    found, by = None, None
    for f in op._factors():
        g = f.op if isinstance(f, _Adjoint) else f
        if not isinstance(g, Multiply) or g._each or hasattr(g, "_inflate"):
            continue
        given = g._argument()
        if not isinstance(given, Scattered):
            continue
        w = given.view
        if w.dim() - bool(g.pairs) - rank != 1:  # coils, and then the places
            return False
        if any(n > 1 and not s for n, s in zip(w.shape, w.stride(), strict=True)):
            return False  # brought in full, and read as what is shared
        if found is not None and (
            found.view.data_ptr() != w.data_ptr()
            or not (g.pairs or found.times is g.times)
        ):
            return False
        # Not into maps that are read as pairs: it would round them again.
        found = Scattered(w, None) if g.pairs else given
        by = None if g.pairs else g.times
    return found, by


def _by_places(passes: Composed):
    from ._native import MAX_RANK, PLACES

    entry = getattr(passes._lib, "mrlang_lines_any_places", None)
    op = passes.op
    rank, places = len(op.ishape), op.ishape[0]
    if entry is None or op.oshape != op.ishape or places < 2:
        return None
    if not 2 <= rank <= MAX_RANK:
        return None
    if not (brought := _brought(op, rank)):
        return None
    scattered, by = brought
    data, steps = (ctypes.c_void_p * MOVES)(), (ctypes.c_int64 * MOVES)()
    count, found, why = ctypes.c_int64(), (ctypes.c_int64 * 5)(), ctypes.c_char_p()
    one = passes._lib.mrlang_lines_any_cut(
        passes._passes.at,
        None if scattered is None else scattered.view.data_ptr(),
        None if by is None else by.data_ptr(),
        *(data, steps, ctypes.byref(count), found, ctypes.byref(why)),
    )
    if not one:
        return None
    single = _Passes(passes._lib, one)
    words = [*[0] * 4, places, passes._passes.at, one, *(d or 0 for d in data)]
    each = 8 * math.prod(op.ishape[1:])
    moves = [each] * 4 + [PLACES, 0, 0, *steps]
    if scattered is None:
        words, moves = [*words, 0], [*moves, 0]
    return entry, words, 2, moves, scattered, single


def _between(plan, device: torch.device) -> int:
    """The most bytes that lie between the kernels of ``plan`` at a time, the operator's
    ends not counted.  One that takes several factors at once has none of the images
    between those: ``C.H F.H M F C`` as a kernel holds a coil at a time."""
    from . import _apply

    steps = [s for s in plan.steps if not _apply._view(s.op)]
    if not steps:
        return 0
    after = [8 * math.prod(s.op.oshape) for s in steps[:-1]]
    most = 0
    for s, ends in zip(steps, pairwise([0, *after, 0]), strict=True):
        inside = _apply._plan(s.op, device) if _apply._is_part(s) else None
        most = max(most, sum(ends) + (_between(inside, device) if inside else 0))
    return most


def _apart_from(op: LinearOperator, device: torch.device, within: int | None = None):
    """``op`` by the kernels of its parts, and the bytes between them, -1 where nothing
    is to be done.  None where one is missing or a part is passes already.  ``within``:
    a part that would take more bytes beside the input is not timed for it."""
    from . import _apply, _choices
    from ._linop import _Compose

    parts = _Compose(op._factors(), simple=True)
    parts.__dict__["_no_passes"] = True
    if op.__dict__.get("_in_lines"):  # their steps are written down already
        parts.__dict__ |= {
            "_in_lines": True,
            "_whole": op.__dict__.get("_whole", False),
        }
        parts._kept["plans"] = dict(op._kept.get("plans", {}))
    parts._kept.update({("gridded", device): None, ("short", device): None})
    try:
        with _choices.within(within):
            plan = _apply._plan(parts, device)
            between = _between(plan, device)  # plans the parts of parts
    except _apply.MissingKernel:
        return None
    if device.type == "cuda" and any(isinstance(s.op, Composed) for s in plan.steps):
        return None
    if all(_apply._view(s.op) for s in plan.steps):  # nothing moves
        return parts, -1
    return parts, between


def _held_back(times: dict, held: dict, most: int, widest: int) -> bool:
    """Whether a way that works in more than ``most`` bytes, and no more than
    ``widest``, is faster by the score than all that work in less, or goes by a plan
    that none of those has, as the score orders plans less well: then it is worth a run
    to read what the kernels hold (``_own_of``).

    Partial Fourier along two axes, 152^3, 9 coils: a plan that works in no memory at
    all left no room for the others.  One of them takes 1.91 ms for its 2.77 and the
    kernels' 2.30, and holds what the kernels do."""
    from ._choices import plan_of

    lean = {plan_of(n) for n in held if held[n] <= most}
    if any(plan_of(n) not in lean for n in held if most < held[n] <= widest):
        return True
    order = sorted(held, key=times.get)
    ahead = itertools.takewhile(lambda n: held[n] > most, order)
    return any(held[n] <= widest for n in ahead)


def _own_of(parts: tuple, op: LinearOperator, device: torch.device) -> int:
    """The bytes that the kernels of ``parts`` (``_apart_from``) work in beside the
    arrays between them, read from a run: what they keep of the driver's memory, and the
    most that one of them took of PyTorch's (``_runtime.room``); 0 where there is no
    room to try.  Without the second the adjoint of samples off the grid passed for
    leaner than passes by the 250 MiB of a grid that both hold (256^3, A40)."""
    from . import _apply, _choices

    beside = 8 * math.prod(op.oshape) + parts[1]
    x = _choices.example(op.ishape, torch.complex64, device, beside)
    if x is None:
        return 0
    _apply._run(parts[0], x)  # which may try ways through a part
    _choices._give_back(device)
    with _runtime.measuring_room(x.device) as peak:
        _apply._run(parts[0], x)
        return _choices._give_back(device) + peak()


def case_of(op: LinearOperator) -> tuple:
    """What tells ``op`` from others in wisdom, as far as names do."""

    def kinds(f) -> tuple:  # of the numbers that its weights are stored in
        held = (f.op if isinstance(f, _Adjoint) else f).__dict__.values()
        return tuple(str(w.dtype) for w in held if isinstance(w, torch.Tensor))

    told = [(f._name(), f.ishape, f.oshape, kinds(f)) for f in op._factors()]
    return tuple(told), os.environ.get("MRLANG_CORE_CACHE", "")


def kernels_of(op: LinearOperator, device: torch.device) -> LinearOperator | None:
    """``op`` by the kernels of its parts where all are there."""
    parts = _apart_from(op, device)
    return None if parts is None else parts[0]


def _forms(op: LinearOperator, device: torch.device) -> dict[str, LinearOperator]:
    """``op`` in each form it is written in, by what the names of its ways begin with:
    with short transforms where samples in a regular pattern allow them
    (``_lattice.stand_in``), and as it was given.  Lines whose places are listed have
    kernels alone, and their ways are those of what was given; so do axes that a solve
    turned, where one was compiled."""
    given = op.__dict__.get("_given")
    if op.__dict__.get("_in_lines"):
        if given is None and device.type == "cpu":
            return {} if _runtime.compiled(op, device) else {"": op}
        return {} if given is None else {"given: ": given}
    return {"": op} if given is None else {"short: ": op, "given: ": given}


def _every_way(op: LinearOperator, device: torch.device, lacking: bool) -> dict:
    """The ``ways`` of all forms."""
    out, seen = {}, set()
    for form, written in _forms(op, device).items():
        for name, way in ways(written, device, lacking).items():
            same = name, *((way.moved, way.work) if isinstance(way, Composed) else ())
            if same not in seen:
                out[form + name] = way
            seen.add(same)
    return out


def _way_of(op: LinearOperator, device: torch.device, name: str) -> Composed | str:
    """That of a name in ``_every_way``, or why not."""
    for form, written in _forms(op, device).items():
        if name.startswith(form):
            return composed(written, device, name[len(form) :])
    return "no way of that name"


#: The kernels of the parts of a product, beside the names of its passes.
PARTS = "kernels"


def _works_in(way: Composed, end: int, spends: bool) -> int:
    """The bytes of a way beside its ends, for one that is listed and one that is
    remembered: the kernels may write over their input (``spends``), and passes that do
    not need an array more, of ``end``."""
    return 8 * way.work + (end if spends else 0)


def _charged(op: LinearOperator, way: Composed) -> int:
    end = 8 * max(math.prod(op.ishape), math.prod(op.oshape))
    return _works_in(way, end, op.__dict__.get("_spends"))


def fits(
    way, op: LinearOperator, device: torch.device, most: int, spends: bool
) -> bool:
    """Whether ``way`` through ``op`` may be taken without a look at others: one that
    was chosen for an operator like it, where it might work in ``most`` bytes."""
    if not isinstance(way, Composed):
        return False
    end = 8 * max(math.prod(op.ishape), math.prod(op.oshape))
    return _works_in(way, end, spends) <= min(
        most, _stream.share(device, _stream.find_split(op))
    )


def _taken(
    op: LinearOperator, passes: Composed, device: torch.device
) -> Composed | None:
    """The way through ``op``, one of ``ways``, or None for the kernels of its parts.
    No formula tells them apart well: slices excited together (2 x 128^3, 8 coils,
    samples picked one by one, 4 threads) took 80 ms for 319.  So they are timed once as
    far as there is patience for it.  Where there is none ``passes``, the way by the
    rules, runs, and on a card the kernels if all are there and the memory is enough."""
    from . import _apply, _choices

    card = _choices.machine(device) if device.type == "cuda" else None
    rate = card.memory if card else _choices.processor().moving[-1][1]

    def seconds(way: Composed) -> float:
        """By the score of a card's launches; for a processor there is none yet."""
        known = way.seconds(card) if card else None
        return way.moved / rate if known is None else known

    # The plan by the rules stands for what the factors' names do not tell, such as
    # which lines were sampled.
    plan = passes.parts, passes.passes, passes.work, passes.launches, passes.moved
    told: dict = {"candidates": {}, "rules": plan, "rules_s": seconds(passes)}
    op._kept["choice", device] = told
    # Memory comes before time, in the trial as well: none is timed that works in more
    # than both the way by the rules and the kernels: launches side by side are 6 to
    # 15 % faster for 4 to 6 times the memory.  Kernels with more between them than the
    # larger of what goes in and comes out do not count, as they do not run either: they
    # go in slabs, or one fused by hand works in less.  A little more is allowed: on a
    # card what PyTorch rounds to, on a processor what its threads work in.
    end = 8 * max(math.prod(op.ishape), math.prod(op.oshape))
    out = 8 * math.prod(op.oshape)
    parts = _apart_from(op, device, out + max(8 * passes.work, end))
    if parts is not None and parts[1] < 0:
        told.update(selected=PARTS, decision="only")
        return None
    split = _stream.find_split(op)
    room, share = _stream.available(device), _stream.share(device, split)
    by_hand = _stream._SETTINGS.get().budget is not None
    if by_hand and split is not None and not op.__dict__.get("_whole"):
        if not _stream.choose(split, device, lock=False).whole:
            parts = None  # a trial runs them whole, and they would go in slabs

    def limit(own: int) -> int:
        """The most a way may work in; ``own``: what the kernels hold themselves."""
        by_parts = 0 if parts is None or parts[1] > end else parts[1] + own
        usual = max(8 * passes.work, by_parts)
        little = _choices.SMALL if card is None else 2 << 20
        usual += max(little, usual // 100)
        asked, least = _stream.manual(device), _stream.least(split)
        told["limit"] = _stream.Limit(usual, least, asked)
        return min(usual, share)

    works_in = functools.partial(_works_in, end=end, spends=op.__dict__.get("_spends"))
    most = limit(0)
    if parts is not None and parts[1] > most:
        parts = None
    elif parts is not None and device.type == "cuda":
        if 8 * (passes.work + math.prod(op.oshape)) > room:
            told.update(selected=PARTS, decision="memory")  # they can go in slabs
            return None

    # A shot of a motion scan is timed as its scan runs it (``_ShotLines._as_called``).
    as_called = op.__dict__.get("_as_called")
    case, among = (case_of(op), plan), ("ways", parts is not None)
    if as_called is not None:
        case = *case, "as called"

    @functools.cache
    def declines() -> bool:
        """Whether the kernel of a shot does not take it, such as an odd number of
        lines on a card.  Only a launch tells: of what it reads the compiler knows the
        form and not the lengths."""
        if as_called is None:
            return False
        beside = out + parts[1]
        x = _choices.example(op.ishape, torch.complex64, device, beside)
        no = x is not None and as_called(x)(None) is None
        _choices._give_back(device)
        return no

    def own_bytes():
        # A speculative measurement can encounter an indivisible grid.
        # Decline just this alternative, leaving fitting passes available.
        nonlocal parts
        try:
            return _own_of(parts, op, device)
        except _stream.WorkspaceError:
            _choices._give_back(device)
            parts = None
            return 0

    if (name := _choices.remembered("passes", case, among, device)) is not None:
        winner, origin = name
        found = None if winner == PARTS else _way_of(op, device, winner)
        # There may be less room than when it was timed.
        work = works_in(found) if isinstance(found, Composed) else 0
        more = parts is not None and card is not None and most < work <= share
        if more and not declines():
            most = limit(own_bytes())
        fits = work <= most
        if fits and not isinstance(found, str) and (found or parts) is not None:
            told.update(selected=winner, decision="wisdom", most=most, origin=origin)
            return found

    if parts is not None and _choices.tries() and declines():
        parts = None  # the passes are what there is
        most = limit(0)
    lined = op.__dict__.get("_in_lines")  # by places that are listed, or turned
    ahead = device.type == "cuda" or (
        lined and ("_given" in op.__dict__ or _runtime.compiled(op, device))
    )
    if card is None and not (ahead and parts) and not _choices.tries():
        # Without a trial the way by the rules is it: the others need no listing, which
        # takes as long as a few iterations.
        if works_in(passes) <= most:
            told.update(selected=None, decision="formula")  # `told` finds its name
            told["most"] = max(most, works_in(passes))
            return passes
    listed = _every_way(op, device, lacking=False)
    held = {n: works_in(w) for n, w in listed.items() if isinstance(w, Composed)}
    own = 0  # bytes that the kernels hold themselves, where that was read
    if card is not None and parts is not None and _choices.tries():
        times = {n: seconds(listed[n]) for n in held}
        if _held_back(times, held, most, share):
            own = own_bytes()
            most = limit(own)
            if parts is not None:
                parts = parts[0], parts[1] + own
    lean = {n: listed[n] for n, bytes_ in held.items() if bytes_ <= most}
    if not lean and parts is not None:
        told.update(selected=PARTS, decision="memory")
        return None
    refused = dict.fromkeys(held.keys() - lean.keys(), "over the limit of memory")
    fits = lean or {(n := min(held, key=held.get)): listed[n]}
    rules = next(iter(fits))
    if card is not None:
        fits = {
            n: fits[n]
            for n in _choices.leading({n: seconds(w) for n, w in fits.items()}, held)
        }
        refused.update(dict.fromkeys(lean.keys() - fits.keys(), "not among the first"))
    told["refused"] = {
        n: _known_of(listed[n], held[n], seconds(listed[n]))
        | {"state": "refused", "reason": why}
        for n, why in refused.items()
        if n not in fits
    }
    # The formula tells what is not worth a trial, and no more: the bytes moved do not
    # know what stays in a cache.  So the way by the rules is only left for one that was
    # timed.  What a kernel of all of ``op`` works in is not known, and on a card the
    # kernels win as a rule.
    # It orders the ways through one plan well, and different plans less so: the first
    # way of each plan is brought near.  A preference, no promise: one that is far off
    # by the formula, or behind the end of the patience, is still left out.
    first, plans, costs = told["rules_s"], {_choices.plan_of(rules)}, {}
    for n in sorted(fits, key=lambda n: seconds(fits[n])):
        s, plan = seconds(fits[n]), _choices.plan_of(n)
        costs[n] = max(first + 0.1 * s, 1.1 * s if plan in plans else 0.0)
        plans.add(plan)
    costs = {n: costs[n] for n in fits}
    for form in _forms(op, device):  # each is looked at, however many bytes it moves
        leads = next((n for n in fits if n.startswith(form)), rules)
        costs[leads] = min(costs[leads], 1.1 * first)
    costs[rules] = first
    if parts is not None and card is not None and not own and _choices.tries():
        # Memory may decide between ways of nearly the same time, so what the kernels
        # hold counts too.  Without it they were taken for leaner by 36 MiB at a peak
        # that was the same.
        if max(held[n] for n in fits) > parts[1] + _choices.SMALL:
            own = own_bytes()
            if parts is not None:
                parts = parts[0], parts[1] + own
    if parts is not None:
        kernels = first / 1.1 if ahead else 1.1 * first
        others = list(costs.items())[1:]
        costs = {rules: first, PARTS: kernels, **dict(others)}
        held[PARTS] = parts[1]
    held = {n: held[n] for n in costs}

    def runs():
        beside = out + max(held.values())
        x = _choices.example(op.ishape, torch.complex64, device, beside)
        if x is None:
            return None
        if as_called is not None:
            names, run = (*fits, PARTS) if parts is not None else (*fits,), as_called(x)
            found = {n: run(fits.get(n)) for n in names}
            _choices._give_back(device)
            return {n: go for n, go in found.items() if go is not None} or None
        given = {n: functools.partial(w._apply_native, x) for n, w in fits.items()}
        if parts is not None:
            given[PARTS] = lambda: _apply._run(parts[0], x)
        if card is not None and not op.__dict__.get("_in_lines"):
            called = {n: _called(op, device, fits.get(n)) for n in given}
            given = {n: functools.partial(run, x) for n, run in called.items()}
        return given

    # The turn of the volume goes ahead of a shot on a card, so nobody waits for what
    # the host does before the shot's own launches.
    how = {"held": held, "among": among, "told": told}
    how["behind"] = as_called is not None
    name = _choices.pick("passes", case, costs, runs, device, **how)
    known = {n: _known_of(fits.get(n), held[n], costs[n]) for n in costs}
    told.update(selected=name, candidates=known)
    told["most"] = max(most, held[name])
    if not lean:  # none is within the limit: the one that works in the least
        told["decision"] = "memory"
    return None if name == PARTS else fits[name]


def _called(op: LinearOperator, device: torch.device, way: Composed | None):
    """``op`` as a call of the user runs it once ``way`` is taken, None for the kernels
    of its parts.  What a call asks before the launch is not the same for both: 40 us
    more for kernels that are asked for in Python, of 0.2 ms for a plane on an A40."""
    from . import _apply

    twin = copy.copy(op)
    for own in ("_keeps", "_origin"):  # plans, and what is written into its weights
        twin.__dict__.pop(own, None)
    twin._kept["composed", device] = way
    # ``op`` is what stands in on the device already.  Made anew for the copy, it would
    # be one that nobody has chosen for, whose trial makes the next copy, without end.
    twin._kept.update({("gridded", device): None, ("short", device): None})

    def run(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return _apply.apply(twin, x)

    return run


def _known_of(way: Composed | None, held: int, seconds: float | None) -> dict:
    """What is known of a way before it runs; None where that is nothing."""
    return {
        "state": "eligible",
        "reason": None,
        "moved_bytes": None if way is None else way.moved,
        "work_bytes": held,
        "launches": None if way is None else way.launches,
        "predicted_s": seconds,
    }


def _arrays(v, kind: str) -> list[torch.Tensor]:
    """The arrays on a ``kind`` of device in a value that an operator keeps."""
    if isinstance(v, torch.Tensor):
        return [v] if _there(v, torch.device(kind)) else []
    if isinstance(v, dict | list | tuple):
        return [
            t
            for x in (v.values() if isinstance(v, dict) else v)
            for t in _arrays(x, kind)
        ]
    return []


def _keepers(op: LinearOperator) -> tuple[list[dict], list, list]:
    """Every dictionary in which ``op`` and what it is made of keep what they make at
    first use, and the plans and the passes in them."""
    from . import _apply

    out, plans, passes, seen, left = [], [], [], set(), [op]
    while left:
        v = left.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        if isinstance(v, Composed):
            passes.append(v)
        if isinstance(v, LinearOperator):
            left += [v.__dict__, v._kept]
        elif isinstance(v, Later):
            left.append(vars(v))
        elif isinstance(v, _stream.Split):  # its slabs
            left.append(v.cache)
        elif isinstance(v, _apply.Plan):
            plans.append(v)
            left += [s.op for s in v.steps]
        elif isinstance(v, dict):
            out.append(v)
            left += v.values()
        elif isinstance(v, list | tuple):
            left += v
    return out, plans, passes


def _leave(before: list[tuple[dict, dict]], op, taken: Composed | None, device) -> None:
    """Drops the arrays that ``op`` and its parts made since ``before``, copies of what
    ``_keepers`` found, but those that ``taken`` runs with.  Trials write out weights
    and tables for every way, and each is kept for the next call of its own way, which
    there will not be: 270 MiB for ten volumes at 192^3 whose kernels had lost.  Who
    needs one after all makes it again.

    A plan, or passes through a part, that run with a dropped array go with it, and how
    they were called.  One that is not found keeps the array (``_apply.Step.made``):
    that costs memory, and never reads what is gone.  Where the kernels of the parts won
    (``taken`` is None) all of them stay, with what they run with."""
    from . import _apply, _choices

    kind = device.type
    keepers, plans, passes = _keepers(op)
    dropped: set[int] = set()

    def places(v) -> set[int]:
        if isinstance(v, Composed):
            v = v._held
        elif isinstance(v, _apply.Plan):
            v = v.held
        return {t.untyped_storage().data_ptr() for t in _arrays(v, kind)}

    used = set().union(*map(places, [*plans, *passes] if taken is None else [taken]))

    def idle(v) -> bool:
        made = places(v)
        if not made or made & used:
            return False
        dropped.update(made)
        return True

    for now, then in before:
        for k, v in list(now.items()):
            if k in then and v is then[k] or k in ("again", "ready"):
                continue
            if isinstance(v, dict) and k not in then:  # tables by device, by kind
                for n in [n for n, t in v.items() if idle(t)]:
                    del v[n]
            elif idle(v):
                if k in then:
                    now[k] = then[k]
                else:
                    del now[k]
    if not dropped:
        return
    for now in keepers:
        for k, v in list(now.items()):
            runs = v[-1] if k in ("again", "ready") else v
            if isinstance(v, _apply.Plan | Composed) or runs is not v:
                if places(runs) & dropped:
                    del now[k]
    _choices._give_back(device)


def by_rules(op: LinearOperator, device: torch.device) -> Composed | None:
    """``op`` as passes wherever there are any, without a trial.  That would run all of
    it, and write out in full what its kernels read so."""
    key = "by rules", device
    if key not in op._kept:
        made = (composed(form, device) for form in _forms(op, device).values())
        op._kept[key] = next((m for m in made if isinstance(m, Composed)), None)
    return op._kept[key]


def chosen(op: LinearOperator, device: torch.device, dtype) -> Composed | None:
    """``op`` as passes wherever there are any and a trial does not show its kernels to
    be faster (``_taken``)."""
    kept = op.__dict__
    if dtype != torch.complex64 or kept.get("_no_passes") or not _forms(op, device):
        return None
    from . import _apply

    if _apply.at_waists(op, device, dtype) is not None:
        return None  # each part as passes
    if op._kept.get(("staged", device)):
        return None  # a kernel holds less than passes through all of it
    if len(op._factors()) < 2 or os.environ.get("MRLANG_COMPOSED") == "0":
        return None
    key = "composed", device
    if key in op._kept and (limit := _limit(op, device)) is not None:
        taken = op._kept[key]
        if limit.passed(None if taken is None else _charged(op, taken), device):
            _forget(op, device)
    if key not in op._kept:
        op._kept[key] = None
        before = [(kept, dict(kept)) for kept in _keepers(op)[0]]
        for written in _forms(op, device).values():
            if isinstance(found := composed(written, device), Composed):
                op._kept[key] = _taken(op, found, device)
                break
        _leave(before, op, op._kept[key], device)
    return op._kept[key]


def needed(op: LinearOperator, device: torch.device) -> int:
    """Bytes that ``op`` works in beside its input and output, by the rules and without
    a trial; -1 where it is not known, and never more than is assumed then."""
    most = 2 * 8 * math.prod(op.ishape)
    if op.__dict__.get("_whole") and "_around" not in op.__dict__:
        # Turned for a solve: a few planes of every coil (``_layout._on_card``).
        plane = max(math.prod(f.oshape) for f in op._factors()) // op.ishape[0]
        return min(8 * 8 * plane, most)
    if op.__dict__.get("_no_passes"):
        return -1
    key = "needed", device
    if key not in op._kept:
        found = (composed(f, device) for f in _forms(op, device).values())
        made = next((f for f in found if isinstance(f, Composed)), None)
        op._kept[key] = -1 if made is None else min(8 * made.work, most)
    return op._kept[key]


def _limit(op: LinearOperator, device: torch.device) -> _stream.Limit | None:
    return op._kept.get(("choice", device), {}).get("limit")


def _forget(op: LinearOperator, device: torch.device) -> None:
    """Drops the way chosen for ``op`` and what runs by it."""
    for key in (("composed", device), ("choice", device), "again", "ready"):
        op._kept.pop(key, None)
    for plans in op._kept.get("plans", {}).values():
        plans.pop(device, None)


def allowed(op: LinearOperator, passes: Composed, device: torch.device):
    """What says before each run whether ``passes`` may take ``op`` whole, or None where
    nothing else could: with slabs or a budget set by hand it goes in slabs instead,
    unless the passes hold no more than that (``_stream.Passes``)."""
    forced = op._kept.get(("choice", device), {}).get("decision") == "forced"
    if forced or op.__dict__.get("_whole"):
        return None
    split = _stream.find_split(op)
    work = _charged(op, passes)
    if split is None and not work:
        return None
    return _stream.Passes(split, work, _limit(op, device), scratch=8 * passes.work)


def force(op: LinearOperator, device: torch.device, way: str) -> None:
    """From now on ``op`` goes the way of this name, one of ``ways`` or ``PARTS``, the
    kernels of its parts.  An error where it cannot; wisdom neither asked nor told."""
    from . import _lattice

    if device.type == "cuda" and device.index is None:  # as an array on it says
        device = torch.device("cuda", torch.cuda.current_device())
    op._kept.clear()  # what would call the way taken before
    op = _lattice.stand_in(op, device)
    found = None
    if way != PARTS and isinstance(found := _way_of(op, device, way), str):
        raise ValueError(f"no way {way!r} through {op!r}: {found}")
    if way == PARTS and _apart_from(op, device) is None:
        raise ValueError(f"no kernels of the parts of {op!r}")
    op._kept["composed", device] = found
    op._kept["choice", device] = {"selected": way, "decision": "forced"}


def told(op: LinearOperator, device: torch.device, *, observe=None) -> dict:
    """What there was to choose from for ``op`` and what was taken, why and by which
    numbers, as docs/design/schedule-audit.md asks for it.  None: not known.
    An optional observer sees only the selected way, after the decision. Its
    kernel records belong to this report alone."""
    from . import _lattice

    op._renew()
    op = _lattice.stand_in(op, device)
    picked = chosen(op, device, torch.complex64)
    kept = op._kept.get(("choice", device), {})
    unknown = dict.fromkeys(("moved_bytes", "work_bytes", "launches", "predicted_s"))
    every = {}
    for name, way in _every_way(op, device, True).items():
        if isinstance(way, str):
            every[name] = {"state": "not_representable", "reason": way, **unknown}
        else:
            every[name] = _known_of(way, 8 * way.work, None)
    if (parts := _apart_from(op, device)) is not None:
        every[PARTS] = _known_of(None, parts[1], None)
    every.update(kept.get("refused", {}) | kept.get("candidates", {}))
    selected = kept.get("selected")
    if selected is None and kept.get("decision") == "formula":  # the first there is
        selected = next(n for n, w in every.items() if w["state"] == "eligible")
    skip = {
        "only": "single choice",
        "forced": "forced by name",
        "formula": "used the prediction without timing",
        "memory": "workspace limit",
        "wisdom": "remembered choice",
    }
    candidates = [{"name": n, **known} for n, known in every.items()]
    if observe is not None and selected in every:
        way = parts[0] if selected == PARTS and parts is not None else picked
        if way is not None and every[selected]["state"] == "eligible":
            row = next(c for c in candidates if c["name"] == selected)
            row["kernels"] = observe(device, way)
    return {
        "level": "plan",
        "parent": "passes",
        "case": [[f._name(), list(f.ishape), list(f.oshape)] for f in op._factors()],
        "candidates": candidates,
        "shortlist": kept.get("shortlist"),
        "preliminary_ms": kept.get("preliminary_ms"),
        "finalists": kept.get("finalists"),
        "skip_reason": None if kept.get("trial_ms") else skip.get(kept.get("decision")),
        "trial_ms": kept.get("trial_ms", {}),
        "origin": kept.get("origin"),
        "selected": selected,
        "decision": kept.get("decision"),
    }


def alone(f: LinearOperator, device: torch.device, dtype) -> LinearOperator | None:
    """A factor that has no kernel of its own, as a pass: a matrix across any images."""
    if dtype != torch.complex64 or os.environ.get("MRLANG_COMPOSED") == "0":
        return None
    found = composed(f, device)
    if isinstance(found, Composed):
        return found

    # A transform that cannot fit a single grid. Each native step sees
    # contiguous storage through its own view. In particular construct any
    # centering phases on that view, never on a flattened transform axis.
    from ._linop import _simplest
    from ._shape import Reshape

    inverse = isinstance(f, _Adjoint)
    fft = f.op if inverse else f
    if (
        type(fft) is not FFT
        or len(fft.ishape) - fft.axes[0] <= 3
        or min(fft.ishape) <= 0
    ):
        return None
    inverse ^= fft._forward is not None
    stages = _call.extension().transform_stages(fft.ishape, fft.axes)
    parts = []
    for shape, axes in reversed(stages) if inverse else stages:
        transform = FFT(shape, axes, centered=fft.centered, inverse=inverse)
        view = Reshape(shape, fft.ishape)
        original = _simplest([view.H, transform, view], simple=True)
        part = _bound(original, _told_of(transform, device), None)
        if isinstance(part, str):
            return None
        parts.append(part)
    return _simplest(parts[::-1], simple=True)


def missing(f: LinearOperator, why: str) -> Exception:
    from ._apply import MissingKernel

    return MissingKernel(f"no passes for {f!r}: {why}")


def _told_of(op: LinearOperator, device: torch.device):
    """The library, the factors of ``op`` as compose.h reads them, how many, and what
    has to live as long as its passes; or why there are none."""
    lib = _library(device)
    if lib is None:
        return "no library of passes"
    held: list = []
    words: list[int] = []
    for f in reversed(op._factors()):
        found = _records(f, device, held)
        if found is None:
            return f"{f._name()} is no factor of passes"
        for record in found:
            words += record
    turns = {id(f._points): f for f in held if _sorts(f)}
    if len(turns) > 1 and any(
        f._group is not None and not f._group["resident"] for f in turns.values()
    ):
        return "samples whose plans take turns on the card"
    given = (ctypes.c_int64 * len(words))(*words)
    return lib, given, ctypes.c_int64(len(words) // WORDS), held


def _by_name(lib):
    """``lib`` with what lists the ways through a product and makes one."""
    place, count = ctypes.c_void_p, ctypes.c_int64
    named = [place, count, ctypes.c_char_p, place, place]
    lib.mrlang_lines_any_named.argtypes = named
    lib.mrlang_lines_any_named.restype = place
    lib.mrlang_lines_any_ways.argtypes = [place, count, ctypes.c_int, place]
    lib.mrlang_lines_any_ways.restype = place
    lib.mrlang_lines_any_way.argtypes = [place, count, place, place]
    lib.mrlang_lines_any_way.restype = ctypes.c_char_p
    lib.mrlang_lines_any_take.argtypes = [place, count]
    lib.mrlang_lines_any_take.restype = place
    lib.mrlang_lines_any_ways_drop.argtypes = [place]
    lib.mrlang_lines_any_ways_drop.restype = None
    lib.mrlang_lines_any_counts.argtypes = [place, place, count]
    lib.mrlang_lines_any_counts.restype = count
    return lib


def composed(
    op: LinearOperator, device: torch.device, way: str | None = None
) -> Composed | str:
    """``op`` as passes on ``device``, or why there are none.  ``way``: one of ``ways``,
    or why not; nothing takes its place."""
    return _bound(op, _told_of(op, device), way)


def _bound(op: LinearOperator, told, way: str | None) -> Composed | str:
    """Bind the flat pass descriptors to the operator with its public shapes."""
    if isinstance(told, str):
        return told
    lib, given, count, held = told
    found, why = (ctypes.c_int64 * 5)(), ctypes.c_char_p()
    if way is None:
        made = lib.mrlang_lines_any(given, count, found, ctypes.byref(why))
    else:
        name = way.encode()
        made = _by_name(lib).mrlang_lines_any_named(
            given, count, name, found, ctypes.byref(why)
        )
    if not made:
        return (why.value or b"no memory").decode()
    if math.prod(op.ishape) == 0 or math.prod(op.oshape) == 0:
        lib.mrlang_lines_any_drop(made)
        return "an empty array"
    return Composed(op, (made, *found), lib, held)


def ways(
    op: LinearOperator, device: torch.device, lacking: bool = True
) -> dict[str, Composed | str]:
    """Every way through ``op`` by its name, all with the same answer: the order of its
    passes, and how threads or a card's blocks go through them.  The one that
    ``composed`` gives comes first; for one that cannot run, why, if ``lacking``."""
    told = _told_of(op, device)
    if isinstance(told, str) or math.prod(op.ishape) * math.prod(op.oshape) == 0:
        return {}
    lib, given, count, held = told
    many = ctypes.c_int64()
    listed = _by_name(lib).mrlang_lines_any_ways(
        given, count, lacking, ctypes.byref(many)
    )
    out: dict[str, Composed | str] = {}
    try:
        for k in range(many.value):
            found, why = (ctypes.c_int64 * 5)(), ctypes.c_char_p()
            name = lib.mrlang_lines_any_way(listed, k, found, ctypes.byref(why))
            name = name.decode()
            if why.value is not None:
                out.setdefault(name, why.value.decode())
                continue
            made = lib.mrlang_lines_any_take(listed, k)
            out[name] = Composed(op, (made, *found), lib, held)
            out[name].way = name
    finally:
        lib.mrlang_lines_any_ways_drop(listed)
    return out
