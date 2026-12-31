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
    _once,
    as_given,
)
from ._nufft import NUFFT, _Ramp
from ._rewrite import ADDS, ALONG, EACH, OWN, REPEATS, beside


def factors_beside(
    terms: Sequence[Sequence[LinearOperator]],
    ndim: int,
    added: torch.Tensor | None = None,
    repeated: torch.Tensor | None = None,
) -> list[LinearOperator] | None:
    """The factors of the one product that ``terms`` are, each a list of
    factors, or None where they are not alike or a factor has no such form.

    The axis of the terms goes before the last ``ndim``.  Where they are added under a
    basis they have, it goes into the axis of the coefficients: those of the first term,
    then those of the second.  ``added``: the terms are summed, and these are the
    weights they begin with, side by side, ``(terms, ...)``.  ``repeated``: they read
    one image, and these are the weights they end with, ``(terms, *image)``."""
    found = beside(terms, repeated is not None, added is not None)
    if found is None:
        return None
    count, first = len(terms), terms[0]
    after = _behind_a_basis(first, found)
    if after is not None:
        out = _into_coefficients(first, found, after, count, added, repeated)
        if out is None:
            return None
        old = [first[place] for _, place, how in found if not how & REPEATS]
        return _paired(out, old) + [
            *_repeated(first[-1].ishape, after, count, repeated)
        ]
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


def _behind_a_basis(first: list, found: list) -> int | None:
    """The axes behind the coefficients of the basis that the terms are added under, or
    None where they have none."""
    for what, place, how in found:
        f = first[place]
        if isinstance(f, NUFFT) and what == ALONG:
            basis = f.basis is not None or (len(f.batch) == 2 and f.batch[1] == 1)
            return len(f.spatial) if basis else None
        if type(f) is Mix and how & ADDS:
            return len(f.ishape) - f.axis - 1
    return None


def _into_coefficients(
    first: list, found: list, ndim: int, count: int, added, repeated
) -> list[LinearOperator] | None:
    """The factors of ``factors_beside`` with ``count`` times the coefficients, without
    what repeats the image (``_repeated``)."""
    out: list[LinearOperator | None] = []
    passed = False
    for what, place, how in found:
        f = first[place]
        if how & REPEATS:
            if (*repeated.shape,) != (count, *f.ishape) or len(f.ishape) > ndim + 1:
                return None
            continue
        if what == ALONG or (what == EACH and how & ADDS):
            new = _with_basis(f, added, ndim) if what == ALONG else _joint(f, added)
            passed = True
        elif not passed:  # the frames
            new = f
        elif how & OWN:
            return None
        else:
            new = _more(f, count, ndim)
        if new is None:
            return None
        out.append(new)
    return out


class _Terms(Multiply):
    """The images once for each term, times weights that they share."""

    _shared = (1,)


def _repeated(image, ndim: int, count: int, by) -> tuple[LinearOperator, ...]:
    """The images times ``by``, those of one term together."""
    from ._shape import Reshape

    lay = (count * math.prod(image[:-ndim]), *image[-ndim:])
    kind = _Terms if len(image) > 2 else Multiply  # what there are kernels for
    return Reshape(lay, (count, *image)), kind(_once(by, 1), image)


def _joint(basis: Mix, weights: torch.Tensor) -> LinearOperator | None:
    """The matrix from the coefficients of all terms to the frames, those of each term
    times its ``weights`` ``(terms, ...)`` over the last axes of the output."""
    behind = basis.oshape[basis.axis :]  # (frames, *samples)
    w = weights
    while w.dim() - 1 > len(behind) and w.shape[1] == 1:
        w = w.squeeze(1)
    if w.dim() - 1 > len(behind):
        return None  # a weight of its own for every coil
    w = w.reshape(len(w), *(1,) * (len(behind) + 1 - w.dim()), *w.shape[1:])
    w = _once(w, 2).to(torch.complex64)
    given = as_given(basis)
    given = given.reshape(
        *given.shape[:2], *(1,) * (len(behind) + 1 - given.dim()), *given.shape[2:]
    )
    # (frames, terms, coefficients, *samples)
    made = w.transpose(0, 1).unsqueeze(2) * given.unsqueeze(1)
    made = made.expand(behind[0], *made.shape[1:]).flatten(1, 2)
    # The samples from the first axis it varies along, whole.
    along = [d for d, n in enumerate(made.shape[2:]) if n > 1]
    kept = behind[1 + along[0] :] if along else ()
    made = made.reshape(*made.shape[:2], *made.shape[made.dim() - len(kept) :])
    made = made.expand(*made.shape[:2], *kept).contiguous()
    shape = (*basis.ishape[: basis.axis], made.shape[1], *behind[1:])
    return Mix(made, shape, axis=basis.axis)


def more_images(factors: list, count: int, ndim: int) -> list[LinearOperator] | None:
    """What makes the spectra of coil images, of ``count`` times the images; without an
    axis for them before the last ``ndim`` it gets one."""
    some = _more if len(factors[-1].ishape) > ndim else _shared
    out = [some(f, count, ndim) for f in factors]
    return None if None in out else out


def _more(f: LinearOperator, count: int, ndim: int) -> LinearOperator | None:
    """``f`` for ``count`` times the coefficients, which are before the last ``ndim``
    axes; None where it tells them apart."""
    if isinstance(f, _Adjoint):
        new = _more(f.op, count, ndim)
        return None if new is None else new.H

    def wider(shape) -> tuple[int, ...]:
        at = len(shape) - ndim - 1
        return (*shape[:at], count * shape[at], *shape[at + 1 :])

    if min(len(f.ishape), len(f.oshape)) <= ndim:
        return None
    if type(f) is FFT:
        if min(f.axes) < len(f.ishape) - ndim:
            return None
        return FFT(wider(f.ishape), axes=f.axes, centred=f.centered)
    if type(f) is Pad:
        return Pad(wider(f.ishape), wider(f.oshape), corner=f.corner)
    if isinstance(f, Coils | _coils.CoilKernels):
        maps = _coils.maps_of(f)
        if maps.dim() == ndim + 2 and maps.shape[1] == 1:
            maps = maps[:, 0]
        if maps.dim() != ndim + 1 or len(f.ishape) != ndim + 1:
            return None
        kept = torch.bfloat16 if f.pairs else torch.complex64 if f._asked else None
        return _coils.coils_of(maps.unsqueeze(1), wider(f.ishape), storage=kept)
    if type(f) in (_Ramp, Sampling, Diagonal):
        w = as_given(f)
        if f.pairs or w.dim() > ndim:
            return None
        return type(f)(w, wider(f.ishape))
    return None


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
        kept = torch.bfloat16 if f.pairs else torch.complex64 if f._asked else None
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

    while weights.dim() > ndim + 1 and weights.shape[1] == 1:
        weights = weights.squeeze(1)
    if weights.dim() > ndim + 1 or len(shape) <= ndim:  # samples in a list
        return None
    lift = (1,) * (ndim + 1 - weights.dim())
    row = weights.reshape(weights.shape[0], *lift, *weights.shape[1:])
    axis = len(shape) - ndim - 1
    return Mix(_row(row, shape[axis:]), shape, axis=axis)


def _with_basis(T: NUFFT, basis: torch.Tensor, ndim: int) -> LinearOperator | None:
    """The transform of all terms' images at once, with their weights along
    the samples as its basis."""
    one, count = tuple(basis.shape[1:]), basis.shape[0]
    has = T.basis is not None or T.batch[1:] == (1,)
    if has:  # (terms, coefficients, frames, ...), the coefficients of a term together
        have = basis.new_ones(1) if T.basis is None else T.basis
        if tuple(have.shape[1:]) != one[: have.dim() - 1]:
            return None
        have = have.reshape(*have.shape, *(1,) * (len(one) + 1 - have.dim()))
        basis = (basis.unsqueeze(1) * have).flatten(0, 1)
    if (
        T.adjoint
        or getattr(T, "_stack_plane", None) is not None
        or len(T.batch) != 1 + (has and T.basis is None)
        or len(T.spatial) != ndim  # sets of maps, added up before the samples
        or T.samples[: len(one)] != one
    ):
        return None
    scale = math.sqrt(math.prod(T.spatial))
    shape = _wider(T.ishape, count, ndim)
    if has:
        shape = (T.batch[0], basis.shape[0], *T.spatial)
    return T._weighted(None if T.weights is None else T.weights * scale, shape, basis)
