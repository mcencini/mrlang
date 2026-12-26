"""One order of the axes for a whole solve.

Along the readout of a Cartesian scan every sample is taken, so the
transform along it and the one back cancel in the normal operator, and what is
left is one flat problem for each place along the readout.  With that axis in
front, each of these is a plane in one piece of memory that fits the cache of a
core: loaded, transformed, sampled and transformed back for every coil before
the next.  The gain needs every array of the solve in that order, the image, the
coil maps, the pattern, the vectors of the solver and the axes its priors work
along, which is why no single operator can take it by itself.

The rule reads what the operators say about their axes (``rules.h``, ``along``)
and names no kind of scan; the cost model says whether it pays (``_cost.turned``).

Anderson, Tamir et al., arXiv 1809.04195, section IV, solve one place along the
readout after the other for the same reason.
"""

from __future__ import annotations

import ctypes
import math
import os
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import torch

from . import _apply, _coils, _cost, _lattice, _runtime, _stream
from ._autograd import live
from ._field import Strained
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    Gradient,
    LinearOperator,
    Mix,
    Pad,
    RealPart,
    Scattered,
    _product,
    _real_parts,
    adjoint_pair,
    as_given,
)
from ._rewrite import _plain, planes
from ._shape import Reshape


class Order:
    """The image's axes in another order, and the normal operator on it."""

    def __init__(self, order: Sequence[int], normal: LinearOperator) -> None:
        self.order, self.normal = tuple(order), normal
        self._back = tuple(sorted(range(len(self.order)), key=self.order.__getitem__))

    def there(self, x: torch.Tensor | None) -> torch.Tensor | None:
        """``x``, whose last axes are those of the image, in the new order."""
        return None if x is None else self._turn(x, self.order)

    def back(self, x: torch.Tensor) -> torch.Tensor:
        """An array of the solve as the caller has them."""
        return self._turn(x, self._back)

    def back_split(self, v: torch.Tensor, G, there) -> torch.Tensor:
        """A split of ADMM, ``G x`` for the caller's transform and ``there`` for
        the same one here: finite differences lie in the order of their axes."""
        v = self.back(v)
        if G is None:
            return v
        if type(G) is Strained:
            return v[G.order(there, self.order)]
        at = [there.axes.index(self.order.index(a)) for a in G.axes]
        return v[at]

    def watch(self, monitor: Callable | None) -> Callable | None:
        """``monitor`` as the solver calls it."""
        return monitor and (lambda i, x: monitor(i, self.back(x)))

    @staticmethod
    def _turn(x: torch.Tensor, order: Sequence[int]) -> torch.Tensor:
        lead = x.dim() - len(order)
        return contiguous(x.permute(*range(lead), *(lead + a for a in order)))


def contiguous(x: torch.Tensor) -> torch.Tensor:
    """``x.contiguous()``.  Where another axis becomes the fastest one on a card, by
    squares through shared memory (runtime/cuda/lines/turned.cuh): two to five times
    faster than PyTorch, which reads entry by entry across memory."""
    if x.is_cuda and not x.is_contiguous() and not x.requires_grad:
        lib = _runtime.solver_library("cuda")
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device).cuda_stream
            out = None if lib is None else by_squares(lib.mrlang_cuda_turned, x, stream)
        if out is not None:
            return out
    return x.contiguous()


def by_squares(turned: Callable, x: torch.Tensor, stream) -> torch.Tensor | None:
    """``x`` in one piece by a card's function, or None where it is not for this."""
    axes = [a for a in range(x.dim()) if x.shape[a] > 1]
    size = one = x.element_size()
    if axes and x.shape[axes[-1]] == 2 and x.stride(axes[-1]) == 1 and size < 8:
        axes, size = axes[:-1], 2 * size  # both parts of a number
    if not axes or len(axes) > 4 or size not in (4, 8):
        return None
    out, table = (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        ctypes.c_int64 * 4,
    )
    none = 4 - len(axes)
    there, here = (
        table(*([0] * none), *(t.stride(a) * one // size for a in axes))
        for t in (x, out)
    )
    shape = table(*([1] * none), *(x.shape[a] for a in axes))
    given = x.data_ptr(), there, out.data_ptr(), here, shape, size, stream
    return out if turned(*given) == 0 else None


def moved(prior, order: Sequence[int]):
    """``prior`` on an image whose axes are in ``order``; None where it does
    not say how."""
    make = getattr(prior, "moved", None)
    return None if make is None else make(tuple(order))


#: Whether the coil maps are read as they lie; None: the rule in ``plan``.
SCATTERED: bool | None = None


def _inside(prior, rank: int) -> bool:
    """Whether the step of a prior, moved, leaves the places along the first
    axis of an image of ``rank`` axes apart."""
    from . import priors  # made on top of the solvers

    if type(prior) in (priors.L2, priors.NonNegative):
        return True
    if type(prior) not in (priors.L1, priors.Wavelet):
        return False
    axes = (*getattr(prior, "axes", ()), *prior.joint_axes)
    return all(a % rank for a in axes)


def plan(
    normal, priors, b: torch.Tensor, device, applications: int, trips: bool = False
):
    """The order for a solve that applies ``normal`` so many times to images
    like ``b``, with the priors for it: ``(Order, priors)``, or None to leave
    everything where it is.  With ``trips`` nothing in the loop asks for a whole
    image, so that products of one place can follow one another."""
    device = b.device if device is None else torch.device(device)
    if device != b.device or b.dtype != torch.complex64:
        return None
    if device.type == "cuda":
        return _on_card(normal, priors, b, applications)
    if device.type != "cpu":
        return None
    if not isinstance(normal, LinearOperator) or normal.ishape != tuple(b.shape):
        return None
    inner, real, weight = about_image(normal)
    if any(_lattice.stand_in(op, device) is not op for op in (normal, inner)):
        return None  # short transforms: the maps are read as they lie
    normal = inner
    found = _flat(normal)
    if found is None or found.kernels is not None or found.corner is not None:
        return None  # kernels: made for a few places at a time (_places.py)
    order, coils, count = found.order, found.coils, found.count
    shape = [b.shape[a] for a in order]
    if not _cost.turned(shape[0], shape[-2:], coils, count, applications):
        return None
    priors = [moved(p, order) for p in priors]
    if any(p is None for p in priors):
        return None
    for p in priors:  # finite differences and what works on the image itself
        G = p.transform(tuple(shape))
        if G is not None and type(G) not in (Gradient, Strained):
            return None
    # The maps in the new order are a second copy of them, read once a product;
    # or they stay as they are and a few places at a time are gathered, once
    # for all the products of a place that follow one another.
    copy = _cost.COMPLEX * coils * b.numel() // count
    inside = trips and all(_inside(p, b.dim()) for p in priors)
    scattered = SCATTERED
    if scattered is None:
        budget = _stream.budget(device)
        scattered = _cost.scattered(count, copy, budget, inside)
        if weight is not None and scattered:  # it goes into a copy
            if 2 * copy > budget:
                return None
            scattered = False
    if weight is not None and scattered:
        return None
    made = found.normal(scattered, weight)
    if not _runtime.line_kernel(made, device):
        return None
    if real is not None:
        made = real_around(made, device)
    return Order(order, made), priors


def _on_card(normal, priors, b: torch.Tensor, applications: int):
    """``plan`` on a card: its kernel keeps a plane in the card's cache where the
    planes lie one behind the other (runtime/cuda/lines/plane.cuh).  In the caller's
    order every product turns the maps, a few places at a time (columns.cuh); a copy
    of them in this order, made once, is up to four times the memory for a quarter of
    the time, so it has to be asked for (``mr.memory(copies=True)``), and is a small
    part of the memory that may go for speed alone (``_cost.copied_on_card``)."""
    asked = os.environ.get("MRLANG_TURNED")  # 0: never, 1: always, for comparisons
    if asked == "0" or not (asked == "1" or _stream.copies()):
        return None
    if not isinstance(normal, LinearOperator):
        return None
    if normal.ishape != tuple(b.shape):
        return None
    found = _flat(normal)
    if found is None or found.lead or found.kernels is not None or found.order[0] == 0:
        return None
    if found.corner is not None or found.maps.device != b.device:
        return None
    if not all(_runtime.transforms(n) for n in found.image[1:]):
        return None
    priors = [moved(p, found.order) for p in priors]
    if any(p is None for p in priors):
        return None
    for p in priors:
        G = p.transform(found.image)
        if G is not None and type(G) not in (Gradient, Strained):
            return None
    copy = found.maps.numel() * found.maps.element_size()
    spare = _stream.spare(b.device)
    if not _cost.copied_on_card(applications, copy, b.numel(), spare):
        return None
    made = found.normal()
    if not _runtime.line_kernel(made, b.device):
        return None
    made._whole = True  # what it holds is a few planes
    return Order(found.order, made), priors


def _constrained(normal: LinearOperator):
    """What is inside a constraint to real images (``mr.RealImage``), and its
    ``RealPart``; ``normal`` itself and None where there is none."""
    factors = normal._factors()
    ends = 0, len(factors)
    while ends[1] - ends[0] > 2:
        first, last = factors[ends[0]], factors[ends[1] - 1]
        if type(first) is Reshape and type(last) is Reshape:
            ends = ends[0] + 1, ends[1] - 1
        elif _real_parts(first, last) and last.count == last.ishape[0]:
            real, ends = last, (ends[0] + 1, ends[1] - 1)
            break
        else:
            return normal, None
    else:
        return normal, None
    inner = factors[ends[0] : ends[1]]
    while len(inner) > 2 and type(inner[0]) is Reshape and type(inner[-1]) is Reshape:
        inner = inner[1:-1]
    known = "_apart" in inner[0].__dict__ or hasattr(inner[0], "terms")
    alone = len(inner) < 2 and not known
    if alone or inner[-1].ishape != normal.ishape:
        return normal, None
    return _product(inner), real


def weighted(normal: LinearOperator):
    """What is inside weights of the image that an encoding has in front of it, such as
    the phase of a diffusion shot, ``D.H @ N @ D``, and their product, a volume for all
    coefficients; ``normal`` itself and None where there are none."""
    factors, weight, volume = normal._factors(), None, tuple(normal.ishape[-3:])
    while len(factors) > 2:
        first, last = factors[0], factors[-1]
        if type(last) is not Diagonal or last.ishape != last.oshape:
            break
        if not adjoint_pair(first, last) or getattr(last, "_live", None) is not None:
            break
        w = as_given(last)
        if w.dim() > len(volume):
            if any(n != 1 for n in w.shape[: -len(volume)]):
                break  # another one for every coefficient
            w = w.reshape(w.shape[-len(volume) :])
        weight = w if weight is None else weight * w
        factors = factors[1:-1]
    if weight is None:
        return normal, None
    inner = _product(factors) if len(factors) > 1 else factors[0]
    return inner, weight.broadcast_to(volume)


def about_image(normal: LinearOperator):
    """``normal`` without what is about the image alone, and that: the ``RealPart``
    of a constraint to real images or None, and the weight that belongs into the coil
    maps, the phase of such an image and the encoding's own, or None."""
    inner, real = _constrained(normal)
    inner, weight = weighted(inner)
    if real is not None and real.scale is not None:
        phase = real.scale
        if weight is not None:
            phase = phase.reshape(phase.shape[-weight.dim() :]) * weight
        weight = phase
    return inner, real, weight


def real_around(made, device) -> LinearOperator:
    """``made`` on real images.  Dropping the imaginary part is a pass on either
    side, not a part of the kernel."""
    R = RealPart(made.ishape, made.ishape[0])
    return _in_steps(R, _lattice.stand_in(made, device), R, device)


def _in_steps(left, made, right, device) -> LinearOperator:
    """``left @ made @ right``, one after the other: ``right`` runs first."""
    whole = left @ made @ right
    steps = [_apply._plan(op, device).steps for op in (right, made, left)]
    plans = whole._kept.setdefault("plans", {}).setdefault(torch.complex64, {})
    plans[device] = _apply.Plan(
        [s for part in steps for s in part],
        fused=False,
        note="what is about the image alone runs around the kernel",
    )
    return whole


def shortened(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator on real images, or behind a weight of the image, whose encoding
    has short transforms or none along the readout (``_lattice.py``), with the
    constraint and the weight around their kernel; None where it is not one."""
    inner, real, weight = about_image(normal)
    if real is None and weight is None:
        return None
    short = _lattice.stand_in(inner, device)
    if short is inner:
        return None
    factors = normal._factors()
    ends = (len(factors) - len(inner._factors())) // 2
    left, right = _product(factors[:ends]), _product(factors[-ends:])
    made = _in_steps(left, short, right, device)
    made._short_why = getattr(short, "_short_why", None)
    return made


class _Lines(Diagonal):
    """Weights of a volume's frequencies that are one along the readout."""

    _shared = (2,)


class _LineMix(Mix):
    """A packed matrix across the coefficients of ``(coils, coefficients, z, y,
    x)``, one for every ``x``: ``weights`` is ``(entries, z, y, 1)``."""

    def __init__(self, weights: torch.Tensor, shape) -> None:
        self.ishape = self.oshape = tuple(shape)
        self.axis, self.packed, self.places, self.runs = 1, True, None, False
        self.weights = weights
        self._keep_live(weights)

    def _emit(self, e) -> str:
        elem = "complex<f32>" if self.weights.is_complex() else "f32"
        w = f"tensor<?x?x?x1x{elem}>"
        return e.emit(
            f"mri.mix {e.weight(self.weights, w)} {{axis = 1, packed = true}} : {w} as {self.type}"  # noqa: E501
        )


def columns(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator whose pattern is alike along the readout, without its
    transform there (runtime/cuda/lines/columns.cuh): a processor's kernel then
    takes a few places of the readout through all coils, and no coil's image is an
    array; a card's holds one coil's volume, of every coefficient of a temporal
    basis.  None where it is not one, or that kernel is missing.  Maps kept as
    k-space kernels are made in a processor's kernel, a piece at a time; on a card
    they are made for the coils of a slab, beside it.  Whole transforms are
    a circulant whether they are centred or not: the weights move, no sign."""
    card = device.type == "cuda"
    if (_runtime.lines() if card else _runtime.cpu_lines()) is None:
        return None
    found = _flat(normal)
    if found is None or found.lead > 1:
        return None
    lead = found.lead
    if found.order[0] != lead + 2 or found.corner is not None:
        return None
    C, w = normal._factors()[-1], found.between
    if not _cost.columned(C.oshape[0], C.ishape, card):
        return None
    if card and not all(_runtime.transforms(n) for n in C.ishape[lead : lead + 2]):
        return None
    if card and lead and C.ishape[0] > 8:  # MRLANG_COLUMNS_MOST
        return None
    w = torch.fft.ifftshift(w, dim=(-2, -1)) if found.centred else w
    w = w[..., None].contiguous()
    F = FFT(C.oshape, axes=(lead + 1, lead + 2), centred=False)
    if lead:
        K = _LineMix(w.float() if w.dtype == torch.bfloat16 else w, C.oshape)
    else:
        K = _Lines(w, C.oshape)
    scale = None
    beside = card and found.kernels is not None
    if found.kernels is not None and not card:
        C, scale = _coils.Made(C), C.scale
    made = C.H @ F.H @ K @ F @ C
    if scale is not None:
        S = Diagonal(scale, C.ishape)
        made = S @ made @ S
    if not _runtime.line_kernel(made, device):
        return None
    made._in_lines, made._whole = True, not beside  # no coil's volume: no slabs
    return made


def rounded(normal, priors, device):
    """``normal`` for a solve with ``priors``: on a card, the product that ``columns``
    makes of it may round the coil maps to 32 bits a number for the few places at
    hand, where turning them is most of its time (runtime/cuda/lines/columns.cuh).

    Only where a prior settles what the samples leave open.  Against exact maps, on
    a processor (48^3, 8 coils, 40 % of the lines), FISTA with wavelets and ADMM with
    total variation end 3e-4 and 6e-4 apart after 40 steps and after 100; plain
    conjugate gradients drift, 8e-4 after 5 steps, 4e-3 after 20, 1e-2 after 40.
    A solver that records a gradient does not ask: ADMM's was 7 % off on an A40."""
    from . import priors as P  # made on top of the solvers

    device = torch.device(device)
    if device.type != "cuda" or not isinstance(normal, LinearOperator):
        return normal
    if not any(_settles(p, P) for p in priors):
        return normal
    key = "rounded", device
    if key not in normal._kept:
        normal._kept[key] = _with_rounded_maps(
            _lattice.stand_in(normal, device), device
        )
    return normal._kept[key] or normal


def _settles(prior, P) -> bool:
    weight = getattr(prior, "weight", 1.0)
    return type(prior) is not P.NonNegative and not (
        isinstance(weight, int | float) and weight == 0
    )


def _with_rounded_maps(made, device) -> LinearOperator | None:
    factors = made._factors()
    if len(factors) != 5 or type(factors[2]) is not _Lines:
        return None
    C = factors[-1]
    if type(C) is not Coils or C.pairs or C._asked or not C.weights.is_complex():
        return None
    C, F = C.rounded(), factors[-2]
    new = C.H @ F.H @ factors[2] @ F @ C
    if not _runtime.line_kernel(new, device):
        return None
    new._in_lines = new._whole = True  # as ``made``
    return new


def outermost(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator whose pattern is alike along the image's first axis, without
    its transform there: the places lie one behind the other already, so on a card
    they are flat images of one launch (runtime/cuda/lines/plane.cuh).  With a basis
    the coefficients lie in front of the places, not behind them, and the volume stays
    whole.  None where it is not one, or that kernel is missing."""
    if device.type != "cuda" or _runtime.lines() is None:
        return None
    found = _flat(normal, axes=(0,))
    if found is None or found.lead or found.kernels is not None:
        return None
    if found.maps.device != device:  # they go over a slab at a time
        return None
    made = found.normal()
    if not _runtime.line_kernel(made, device):
        return None
    made._in_lines = made._whole = True  # what it holds is a few planes
    return made


def maps_inside(op: LinearOperator, device) -> LinearOperator | None:
    """A product between maps kept as k-space kernels, with the maps made in its
    kernel, a piece at a time (runtime/cuda/lines/made.cuh); None where a processor
    has no such kernel."""
    factors = op._factors()
    C = factors[-1]
    if device.type != "cpu" or type(C) is not _coils.CoilKernels or len(factors) < 3:
        return None
    if not adjoint_pair(factors[0], C) or len(C.ishape) != 3:
        return None
    if not _cost.made_inside(C.oshape[0], C.ishape):
        return None  # small enough for all maps to be made once and kept
    M = _coils.Made(C)
    made = [M.H, *factors[1:-1], M]
    if C.scale is not None:
        S = Diagonal(C.scale)
        made = [S, *made, S]
    made = _product(made)
    if _runtime.cpu_lines() is None or not _runtime.line_kernel(made, device):
        return None
    made._in_lines = made._whole = True  # no coil's volume, so nothing for slabs
    made._short_why = getattr(op, "_short_why", None)
    return made


def _same(weights: torch.Tensor, axis: int) -> bool:
    """Whether weights given in full are alike all along ``axis``."""
    if weights.stride(axis) == 0:
        return True
    first = weights.narrow(axis, 0, 1)
    if not torch.equal(weights.narrow(axis, weights.shape[axis] - 1, 1), first):
        return False
    return bool((weights == first).all())


def _volume(space) -> tuple[int, ...]:
    """Sizes over the volume: an axis in front may not be given at all."""
    return (1,) * (3 - len(space)) + tuple(space)


def _alike(f: LinearOperator, axis: int) -> tuple[int, ...]:
    """The axis of the weights of ``f`` that is ``axis`` of the volume, where
    they are alike along it.  Read off the values where nothing else says so."""
    w, matrix = as_given(f), type(f) is Mix
    at = w.dim() - 3 + axis
    if at < int(matrix):  # not given at all
        return ()
    known = w.shape[at] == 1 != f.oshape[axis - 3]
    known = known or (not matrix and len(f.oshape) - 3 + axis in f._constant)
    return (at,) if known or _same(w, at) else ()


#: Bytes that may stay on a card between two solves.
SMALL = 1 << 20


def _flat(normal: LinearOperator, axes: Sequence[int] = (2, 1, 0)):
    """``_flat_now``, kept with the operator: it reads the pattern, which waits for a
    card.  Not where a weight is learned; read again once one has been written into."""
    factors = [_plain(f)[0] for f in normal._factors()]
    given = [v for f in factors for v in vars(f).values() if torch.is_tensor(v)]
    given += [f._spread.view() for f in factors if "_spread" in vars(f)]
    if any(map(live, factors)) or any(v.is_inference() for v in given):
        return _flat_now(normal, axes)
    kept, key, now = normal._kept, ("flat", tuple(axes)), [v._version for v in given]
    if key not in kept or kept[key][0] != now:
        kept[key] = now, _flat_now(normal, axes)
    return kept[key][1]


def _flat_now(normal: LinearOperator, axes: Sequence[int]):
    """The normal operator ``C.H F.H K F C`` of a volume where ``K``, a
    pattern or a matrix across coefficients, is alike along one axis, as a
    ``Flat``; None where it is not one.  The transform may be zero-filled along
    the other axes, and leave out the first: a stack of stars.  The rule is
    VolumeIntoPlanes in NormalRules.cpp.  ``axes``: those of the volume that
    will do, the first of them first."""
    found = normal.__dict__.get("_apart")
    if found is not None:  # made in this form (_encodings._stacked)
        return found if found.order[0] - found.lead in axes else None
    factors = normal._factors()
    C = factors[-1]
    kernels = type(C) is _coils.CoilKernels
    if len(factors) < 5 or not (kernels or type(C) is Coils):
        return None
    if kernels and len(C.spatial) != 3:  # frames of a slice are no volume
        return None
    inner = [_plain(f)[0] for f in factors[1:-1]]
    if any(getattr(f, "_live", None) is not None for f in (C, *inner)):
        return None
    if any(type(f) in (_Lines, _LineMix) for f in inner):  # a slab of `columns`
        return None
    if any(
        getattr(f, "pairs", 0) or getattr(f, "places", None) is not None for f in inner
    ):
        return None
    # Read along one axis at a time: the first that will do is taken.
    for axis in axes:
        found = planes(factors, lambda f, axis=axis: _alike(f, axis))
        if found is not None and found[0] == axis:
            break
    else:
        return None
    _, _, F, fill, between = found
    rank = len(C.ishape)
    lead = rank - 3
    if len(F.axes) == 2 and not kernels and C._ones and not lead:
        return None  # frames that share their maps
    volume = F.oshape[-3:]
    kept = [a for a in range(3) if a != axis]
    order = (lead + axis, *range(lead), *(lead + a for a in kept))

    if kernels:
        maps = C
    else:
        maps = C.weights  # (coils, [1 or coefficients,] z, y, x)[, 2 for pairs]
        if lead and maps.shape[1] != 1:
            return None
        axes = (0, *(1 + a for a in order), *([rank + 1] if C.pairs else []))
        maps = maps.permute(axes)
    weights = []
    for f in between:
        g, adjoint = _plain(f)
        w = as_given(g)
        before = int(lead > 0)  # the matrix of every sample
        w = w.reshape(*w.shape[:before], *_volume(w.shape[before:]))
        w = w.expand(*w.shape[:before], *volume).select(before + axis, 0)
        w = w.float() if w.dtype == torch.bfloat16 and not lead else w
        weights.append(w.conj() if adjoint else w)
    if lead:
        (between,) = weights
    else:
        between = math.prod(weights[1:], start=weights[0])
        if between.is_complex():
            if bool((between.imag != 0).any()):
                return None
            between = between.real
        between = between.contiguous()
    how = (F.centered, None if fill is None else fill.corner)
    return Flat(C.oshape[0], order, maps, C.pairs, between, how, C.ishape)


class Flat:
    """What ``_flat`` found: the coil maps with the places in front of the
    image's plane, read where they lie, and what is alike at every place.  Maps
    kept as k-space kernels stay the ``CoilKernels`` they are."""

    def __init__(self, coils, order, maps, pairs, between, how, shape) -> None:
        self.order, self.maps, self.pairs = order, maps, pairs
        self.between, self.shape = between, shape
        #: Whether the transform is centred; and whether the zeros follow the
        #: image, or lie around it, where it is zero-filled (else None).
        self.centred, self.corner = how
        self.image = tuple(shape[a] for a in order)
        self.lead = len(shape) - 3
        self.coils, self.count = coils, self.image[1] if self.lead else 1
        self.kernels = maps if isinstance(maps, _coils.CoilKernels) else None
        self._crossing: _Crossing | None = None
        self._few: dict = {}

    def lent(self, to, places: int, device) -> tuple:
        """An array for the maps of so many places, what is alike at all of them and
        the operator between them (``around``), for as long as ``to`` lives.  The
        operator waits for the next solve, with its kernels and plans; the memory of the
        maps does not.  Those plans have addresses in them, so they serve again where
        the maps come to lie where they were, as an allocator that is asked for the same
        arrays in the same order nearly always has it."""
        key = places, str(device)
        at, found = self._few.pop(key, (0, None))  # nobody else's meanwhile
        if found is not None:
            maps, between, _ = found
            maps.untyped_storage().resize_(maps.numel() * maps.element_size())
            if maps.data_ptr() != at:
                found = maps, between, self.around(maps, between)
        else:
            maps, between = self.room(places, device), self.between.to(device)
            found = maps, between, self.around(maps, between)
        weakref.finalize(to, self._back, key, found).atexit = False
        return found

    def _back(self, key, found) -> None:
        maps, between, _ = found
        at = maps.data_ptr()
        maps.untyped_storage().resize_(0)
        self._crossing = None  # it has page-locked memory
        # A large copy on the card is not to stay there.
        small = between.numel() * between.element_size() <= SMALL
        self._few = {key: (at, found)} if between is self.between or small else {}

    def room(self, places: int, device) -> torch.Tensor:
        """An array for the maps of so many places."""
        if self.kernels is not None:
            middle = (1,) * self.lead
            shape = (self.coils, places, *middle, *self.image[-2:])
            return torch.empty(shape, dtype=torch.complex64, device=device)
        shape = (self.coils, places, *self.maps.shape[2:])
        # As the kernels read them: they would make a copy of maps in double, and not
        # see the ones of the next places.
        single = {torch.complex128: torch.complex64, torch.float64: torch.float32}
        dtype = single.get(self.maps.dtype, self.maps.dtype)
        return torch.empty(shape, dtype=dtype, device=device)

    def fill(self, room: torch.Tensor, first: int, phase=None) -> None:
        """The maps of the places from ``first`` on, into what ``room`` made,
        times the ``phase`` there, if the image has one (``normal``)."""
        if self.kernels is not None:
            axis = self.order[0] - self.lead
            _coils.maps_at(self.kernels, axis, first, room)
        else:
            maps, into = self.maps, room
            if self.pairs:  # both parts of an entry in one step
                maps, into = maps.view(torch.int32), room.view(torch.int32)
            if into.is_cuda and maps.device.type == "cpu":
                if self._crossing is None:
                    self._crossing = _Crossing(maps, into)
                self._crossing.fill(into, first)
            else:
                _bring(maps.narrow(1, first, into.shape[1]), into)
        if phase is not None:
            some = self._turned(phase).narrow(0, first, room.shape[1])
            _times(room, some.contiguous(), self.pairs, room)

    def _turned(self, phase: torch.Tensor) -> torch.Tensor:
        """A volume with its axes in this order."""
        order = [a - self.lead for a in self.order if a >= self.lead]
        return phase.reshape(self.shape[self.lead :]).permute(order)

    def normal(self, scattered: bool = False, phase: torch.Tensor | None = None):
        """The operator on the image in this order.  ``phase``: of the image,
        one volume for all coefficients; it goes into the copy of the maps."""
        maps = self.maps
        if phase is not None:
            maps = _times(maps, self._turned(phase), self.pairs)
        made = self.around(maps if scattered else contiguous(maps), self.between)
        made._in_lines = True  # only these kernels join the solver's passes
        return made

    def around(self, maps: torch.Tensor, between: torch.Tensor) -> LinearOperator:
        """The operator on as many places as ``maps`` has."""
        image = (maps.shape[1], *self.image[1:])
        full = (self.coils, *image)
        D = _Placed(maps, image, self.pairs)
        wide = (*full[:-2], *between.shape[-2:])
        flat = FFT(wide, axes=(-2, -1), centred=self.centred)
        if self.lead:
            K = Mix(between, wide, axis=2, packed=True)
        else:
            K = Diagonal(between, wide)
        if self.corner is None:
            return D.H @ flat.H @ K @ flat @ D
        Z = Pad(full, wide, corner=self.corner)
        return D.H @ Z.H @ flat.H @ K @ flat @ Z @ D


def several(normal: LinearOperator) -> Several | None:
    """The normal operator of encodings of one image that differ in their pattern and in
    the weight of the image before them, such as shots with a phase each, a sum of
    ``D.H @ N @ D``; None where a term is no ``Flat`` or their arrays are not alike."""
    from ._algebra import _Block  # made on top of this

    if type(normal) is not _Block or (normal.iaxis, normal.oaxis) != (None, None):
        return None
    terms = []
    for a, term in normal.terms:
        inner, real, weight = about_image(term)
        found = _flat(inner) if real is None else None
        if found is None or found.kernels is not None:
            return None
        terms.append((a, found, weight))
    kinds = {
        (f.order, f.coils, f.maps.dtype, f.pairs, *f.maps.shape, f.maps.device)
        + (f.between.dtype, *f.between.shape, f.centred, f.corner)
        for _, f, _ in terms
    }
    return Several(terms) if len(kinds) == 1 else None


class Several:
    """What ``several`` found, with what ``Places`` asks of a ``Flat``.  The maps of the
    places at hand, times the weight of each term, lie one term after the other."""

    def __init__(self, terms: list) -> None:
        self.terms, first = terms, terms[0][1]
        self.order, self.image, self.lead = first.order, first.image, first.lead
        self.shape, self.count = first.shape, first.count
        self.coils = len(terms) * first.coils
        # The maps of the next places are asked for here, whatever they are.
        self.kernels = self

    def room(self, places: int, device) -> torch.Tensor:
        one = self.terms[0][1].room(places, "meta")
        shape = len(self.terms) * one.shape[0], *one.shape[1:]
        return torch.empty(shape, dtype=one.dtype, device=device)

    def fill(self, room: torch.Tensor, first: int, phase=None) -> None:
        each = room.chunk(len(self.terms))
        for (_, one, weight), into in zip(self.terms, each, strict=True):
            both = weight is not None and phase is not None
            alone = weight if phase is None else phase
            one.fill(into, first, weight * phase if both else alone)

    @property
    def between(self) -> torch.Tensor:
        return torch.stack([f.between for _, f, _ in self.terms])

    def around(self, maps: torch.Tensor, between: torch.Tensor) -> LinearOperator:
        """The sum of the terms.  They are not compared, as sums are when a user writes
        them: the maps are not there yet."""
        from ._algebra import _Block

        each = zip(self.terms, maps.chunk(len(self.terms)), between, strict=True)
        return _Block([(a, f.around(m, w)) for (a, f, _), m, w in each])


def _bring(maps: torch.Tensor, into: torch.Tensor) -> None:
    """``into.copy_(maps)`` for coils of places in front of a plane.  Where the
    places are neighbours in memory a coil's are packed first as they lie, and
    turned over within the cache: read across, every entry is a line of memory
    of its own, and at powers of two those lines push each other out.  All of
    256^3 with 4 coils, 16 places at a time, 4 cores: 484 to 122 ms; 90 x 128 x
    128 with 12: 82 to 29; 40 x 270 x 310: 76 to 66."""
    host = into.device.type == maps.device.type == "cpu"
    if not host or maps.stride(1) != 1 or maps.shape[1] < 8:
        into.copy_(maps)
        return
    rest = range(1, maps.dim() - 1)
    packed = maps.new_empty((*maps.shape[2:], maps.shape[1]))
    turned = packed.permute(len(rest), *(a - 1 for a in rest))
    for one, to in zip(maps, into, strict=True):
        packed.copy_(one.permute(*rest, 0))
        to.copy_(turned)


class _Crossing:
    """Coil maps in host memory, brought to a card a few places at a time.  Along the
    readout those are read across memory, which takes longer than the way to the card,
    so the next ones are gathered into page-locked memory while the card works on
    those at hand (the overlap of bartorch's ``Patchwise``, here for the maps)."""

    def __init__(self, maps: torch.Tensor, like: torch.Tensor) -> None:
        self.maps, self.size = maps, like.shape[1]
        shape, dtype, pinned = like.shape, like.dtype, like.is_cuda
        self.slots = [_locked(shape, dtype, pinned) for _ in range(2)]
        self.left: list = [None, None]  # when each has been read by the card
        self.turn, self.coming = 0, None
        self.worker = ThreadPoolExecutor(1, "mrlang-maps")

    def _gather(self, first: int, turn: int) -> torch.Tensor:
        if self.left[turn] is not None:
            self.left[turn].synchronize()
        _bring(self.maps.narrow(1, first, self.size), self.slots[turn])
        return self.slots[turn]

    def fill(self, into: torch.Tensor, first: int) -> None:
        ready = None
        if self.coming is not None:
            at, turn, gathered = self.coming
            ready = gathered.result()  # also where it is not wanted: it has the slot
            self.coming = None
        if ready is None or at != first:
            turn = self.turn
            ready = self._gather(first, turn)
        into.copy_(ready, non_blocking=True)
        if into.is_cuda:
            self.left[turn] = torch.cuda.current_stream(into.device).record_event()
        self.turn = 1 - turn
        # After the last places a solver begins again.
        last = self.maps.shape[1] - self.size
        after = 0 if first >= last else min(first + self.size, last)
        if last:
            gathered = self.worker.submit(self._gather, after, self.turn)
            self.coming = after, self.turn, gathered


def _locked(shape, dtype, pinned: bool) -> torch.Tensor:
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=pinned)
    except RuntimeError:  # no more memory may be page-locked
        return torch.empty(shape, dtype=dtype)


def _times(maps: torch.Tensor, phase: torch.Tensor, pairs: bool, out=None):
    """Coil maps, as they are stored, times one volume, in a copy or in ``out``.
    Maps in half precision are rounded once more, by as much as when they were
    stored."""
    out = torch.empty(maps.shape, dtype=maps.dtype) if out is None else out
    for one, into in zip(maps, out, strict=True):  # a coil at a time
        if pairs:
            one = torch.view_as_complex(one.float().contiguous())
        one = one * phase.reshape(one.shape)
        into.copy_(torch.view_as_real(one) if pairs else one)
    return out


class _Placed(Coils):
    """Coil maps with an axis of places in front of the image's plane, which
    all its coefficients see: ``(coils, places, 1, y, x)``, and the parts last
    for ``pairs``.  Maps that are not in one piece are read as they lie."""

    def __init__(self, maps: torch.Tensor, image, pairs: bool) -> None:
        self._shared = self._ones = (2,) if len(image) == 4 else ()
        self.ishape = tuple(image)
        self.oshape = (maps.shape[0], *self.ishape)
        self.weights, self.pairs = maps, pairs
        self._constant = tuple(1 + d for d in self._ones)

    def _argument(self):
        # By the weights it has now: a part for some coils is a copy of this with
        # weights of its own (``_stream``), one tensor for the maps and their adjoint.
        w = self.weights
        if w.is_contiguous():
            return w
        if (
            "_mrlang_scattered" not in w.__dict__
        ):  # an alias: ``w`` does not hold itself
            w.__dict__["_mrlang_scattered"] = Scattered(w.view(w.shape))
        return w.__dict__["_mrlang_scattered"]
