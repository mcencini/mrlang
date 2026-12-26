"""Terms that are the same product but for some weights, as one product.

Frames, contrasts and segments along a readout are terms of a sum or a block
operator.  ``SideBySide`` in compiler/lib/Dialect/MRI/NormalRules.cpp says
which factors they share and which hold weights of each term; here those
factors are made, on tensors with an axis for the terms in front of the
spatial ones.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from . import _coils
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    Sampling,
    _Adjoint,
    as_given,
)
from ._nufft import NUFFT, _Ramp


def factors_beside(
    terms: Sequence[Sequence[LinearOperator]],
    ndim: int,
    added: torch.Tensor | None = None,
    repeated: torch.Tensor | None = None,
) -> list[LinearOperator] | None:
    """The factors of the one product that ``terms`` are, each a list of
    factors, or None where they are not alike or a factor has no such form.

    The axis of the terms goes before the last ``ndim``.  ``added``: the
    terms are summed, and these are the weights they begin with, side by
    side, ``(terms, ...)``.  ``repeated``: they read one image, and these are
    the weights they end with, ``(terms, *image)``."""
    from ._rewrite import ADDS, ALONG, EACH, OWN, REPEATS, beside

    found = beside(terms, repeated is not None, added is not None)
    if found is None:
        return None
    count, first = len(terms), terms[0]
    out: list[LinearOperator | None] = []
    for what, place, how in found:
        f = first[place]
        if what == ALONG:
            new = _with_basis(f, added, ndim)
        elif what != EACH:  # applied to the sum, whose axis has length one
            new = _shared(f, 1, ndim)
        elif how & ADDS:
            new = _row_of(added, _wider(f.ishape, count, ndim), ndim)
        elif how & REPEATS:
            fits = tuple(repeated.shape) == (count, *f.ishape)
            new = Multiply(repeated, f.ishape) if fits else None
        elif how & OWN or (count == 1 and type(f) is Diagonal):
            new = _stacked([t[place] for t in terms], ndim)
        else:
            new = _shared(f, count, ndim)
        if new is None:
            return None
        out.append(new)
    # One operator for a factor and its adjoint: one argument of the kernel.
    return _paired(out, [first[place] for _, place, _ in found])


def _paired(new: list, old: list) -> list[LinearOperator]:
    seen: dict = {}
    for i, f in enumerate(old):
        g, adjoint = (f.op, True) if isinstance(f, _Adjoint) else (f, False)
        key = g.__dict__.get("_alike", id(g.__dict__))
        if key in seen:
            other, was = seen[key]
            if other.oshape == (new[i].ishape if adjoint != was else new[i].oshape):
                new[i] = other.H if adjoint != was else other
        else:
            seen[key] = new[i], adjoint
    return new


def _wider(shape: Sequence[int], count: int, ndim: int) -> tuple[int, ...]:
    at = len(shape) - ndim
    return (*shape[:at], count, *shape[at:])


def _shared(f: LinearOperator, count: int, ndim: int) -> LinearOperator | None:
    """``f`` for every term; None where that has no form of its own."""
    if isinstance(f, _Adjoint):
        new = _shared(f.op, count, ndim)
        return None if new is None else new.H
    if type(f) is FFT:
        at = len(f.ishape) - ndim
        axes = [a + (a >= at) for a in f.axes]
        return FFT(_wider(f.ishape, count, ndim), axes=axes, centred=f.centered)
    if type(f) is Pad:
        shapes = (_wider(s, count, ndim) for s in (f.ishape, f.oshape))
        return Pad(*shapes, corner=f.corner)
    if isinstance(f, Coils | _coils.CoilKernels):
        maps = _coils.maps_of(f)
        if maps.dim() != ndim + 1 or len(f.ishape) != ndim:
            return None
        kept = torch.bfloat16 if f.pairs else None
        return _coils.coils_of(maps.unsqueeze(1), (count, *f.ishape), storage=kept)
    if type(f) in (_Ramp, Sampling, Diagonal):
        w = as_given(f)
        if f.pairs or w.dim() > ndim:
            return None
        return type(f)(w, _wider(f.ishape, count, ndim))
    return None


def _stacked(own: list[LinearOperator], ndim: int) -> LinearOperator | None:
    """A diagonal of each term, side by side."""
    f = own[0]
    if isinstance(f, _Adjoint):
        new = _stacked([g.op for g in own], ndim)
        return None if new is None else new.H
    parts = [as_given(g) for g in own]
    one = parts[0]
    if f.pairs or one.dim() != ndim:
        return None
    if any(w.shape != one.shape or w.dtype != one.dtype for w in parts):
        return None
    kept = torch.bfloat16 if one.dtype == torch.bfloat16 else None
    shape = _wider(f.ishape, len(own), ndim)
    return Diagonal(torch.stack(parts), shape, storage=kept)


def _row_of(weights: torch.Tensor, shape, ndim: int) -> LinearOperator | None:
    """What adds the terms up under ``weights``: a matrix of one row."""
    from ._encodings import _row

    if weights.dim() > ndim + 1 or len(shape) <= ndim:  # samples in a list
        return None
    lift = (1,) * (ndim + 1 - weights.dim())
    row = weights.reshape(weights.shape[0], *lift, *weights.shape[1:])
    axis = len(shape) - ndim - 1
    return Mix(_row(row, shape[axis:]), shape, axis=axis)


def _with_basis(T: NUFFT, basis: torch.Tensor, ndim: int) -> LinearOperator | None:
    """The transform of all terms' images at once, with their weights along
    the samples as its basis."""
    one = tuple(basis.shape[1:])
    if (
        T.adjoint
        or getattr(T, "_stack_plane", None) is not None
        or len(T.batch) != 1
        or len(T.spatial) != ndim  # sets of maps, added up before the samples
        or T.samples[: len(one)] != one
    ):
        return None
    scale = math.sqrt(math.prod(T.spatial))
    return NUFFT(
        T.traj,
        _wider(T.ishape, basis.shape[0], ndim),
        weights=None if T.weights is None else T.weights * scale,
        toeplitz=T.asked,
        tolerance=T.tolerance,
        upsampling=T.upsampling,
        psf_tolerance=T.psf_tolerance,
        psf_upsampling=T.psf_upsampling,
        max_batch=T.max_batch,
        basis=basis,
        storage=torch.float32 if T._unrounded else T.storage,
    )
