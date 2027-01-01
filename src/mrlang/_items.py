"""A solve taken apart into items that have nothing to do with one another.

Frames, cardiac or respiratory phases and contrasts with samplings of their own
make a normal operator that never looks from one to the next, Cartesian or not.
Where no prior does either, all iterations run on one item (on a few of them,
where they are small planes) before the next is looked at: the solver's vectors
are those of an item, and on a card its function, data and image cross once in a
solve and not once in an iteration.  Beside a prior along time, the linear solves
inside ADMM still go item by item (``runtime/parts.h``).  Every item has steps of
its own, as every place along the readout has in ``_places.py``, which then takes
the items apart in turn.
"""

from __future__ import annotations

import copy
import ctypes
import functools
import math
import threading
import types
from collections.abc import Callable, Sequence

import torch

from . import _apply, _coils, _composed, _lattice, _layout, _native, _rewrite, _stream
from ._algebra import _Block, scaled
from ._autograd import live
from ._call import extension
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    Gradient,
    LinearOperator,
    Mix,
    Pad,
    Sampling,
    _once,
    _product,
    adjoint_pair,
    as_given,
)
from ._rewrite import _plain
from ._shape import Permute, Reshape


class Separate:
    """The items of a normal operator.  ``there``: the shape and the strides of
    an image with its items in front, ``(items, *inner)``; ``axes``: those of the
    image they are; ``one(first, size)``: the operator of so many of them, of one
    without their axis for ``size`` 0."""

    def __init__(self, view: torch.Tensor, one: Callable, at: int, rank: int):
        self.shape, self.stride, self.one = tuple(view.shape), view.stride(), one
        #: Where the axis of the items lies in the images of an operator of several.
        self.at = at
        #: Whether they are one operator now, and not one each.
        self.whole = False
        self.count, self.inner = self.shape[0], self.shape[1:]
        self.rank = rank
        self.axes: tuple[int, ...] = ()
        #: Whether an operator of ``one`` has weights of its own, in a copy.
        self.copies = False
        #: Makes one operator for so many items that serves them all in turn, by its
        #: ``at(first)``, where ``one`` does not (``by_passes``).  ``few(size, most)``:
        #: for its maps alone it may take so many bytes.
        self.few: Callable | None = None
        #: Whether an operator is a sum, whose terms read the image once more each.
        self.summed = False

    def apart(self, rest: tuple[int, ...]) -> None:
        """Images with the axes ``rest`` behind the items, which the operator may have
        as one: slices excited together and the coefficients of each."""
        stride = self.stride[1:]
        if rest == self.inner or list(stride) != sorted(stride, reverse=True):
            return
        before = math.prod(self.inner[: self.at])
        at = [k for k in range(len(rest)) if math.prod(rest[:k]) == before]
        # Every axis of the operator is one of these or several neighbours.
        ends = {math.prod(rest[k:]) for k in range(len(rest) + 1)}
        if not at or any(
            math.prod(self.inner[k:]) not in ends for k in range(len(self.inner))
        ):
            return
        joined, one, now = self.inner, self.one, self.at

        def split(first: int, size: int) -> LinearOperator:
            some = (size,) if size else ()
            into = *joined[:now], *some, *joined[now:]
            lay = Reshape(into, (*rest[: at[-1]], *some, *rest[at[-1] :]))
            return lay.H @ one(first, size) @ lay

        self.one, self.at, self.inner = split, at[-1], rest
        view = torch.empty(rest, device="meta").stride()
        # The items lie in front of some of the axes, and behind others.
        step = self.stride[0]
        near = [
            s * self.count if s * n > step else s
            for s, n in zip(view, rest, strict=True)
        ]
        self.shape, self.stride = (self.count, *rest), (step, *near)

    def view(self, x: torch.Tensor) -> torch.Tensor:
        """``x``, an image in one piece, with the items in front."""
        return x.as_strided(self.shape, self.stride, x.storage_offset())


def separate(normal: LinearOperator) -> Separate | None:
    """The items of ``normal``, or None where it has none."""
    kept = normal.__dict__
    if "_separate" not in kept:
        kept["_separate"] = _separate(normal)
    return kept["_separate"]


def by_passes(
    normal: LinearOperator, device, seen: set[int], sure: bool = False
) -> Separate | None:
    """The places along an axis of the image that no factor of ``normal`` and nothing
    else looks along (``seen``), by a rule of the factors alone (runtime/common/cut.h):
    whatever kind of product it is, where the general passes take it.  ``sure``: nothing
    else is as fast for a few of them, so there is no need to try."""
    if live(normal) or normal.ishape != normal.oshape:
        return None
    few = _few_of(normal, device, sure)
    if few is None:
        return None
    view = torch.empty(normal.ishape, device="meta")
    # The more there are along an axis, the less memory a few of them take.
    for axis in sorted(range(view.dim()), key=lambda a: -view.shape[a]):
        if view.shape[axis] < 2 or axis in seen:
            continue
        if (one := few(axis, 1)) is None:
            continue
        found = Separate(view.movedim(axis, 0), None, one.axis, view.dim())
        found.whole, found.axes, found.summed = True, (axis,), bool(_terms(normal))
        found.few = functools.partial(few, axis)
        return found
    return None


def _terms(op: LinearOperator) -> list[tuple]:
    """The terms of a sum, each with what stands around the sum, as the step to a real
    image does; none where ``op`` is not one sum."""
    if "terms" not in op._kept:
        factors = op._factors()
        sums = [
            k
            for k, f in enumerate(factors)
            if type(f) is _Block and (f.iaxis, f.oaxis) == (None, None)
        ]
        found = []
        if len(sums) == 1:
            (k,) = sums
            before, after = factors[:k], factors[k + 1 :]
            found = [
                (a, _product([*before, *t._factors(), *after]))
                for a, t in factors[k].terms
            ]
        op._kept["terms"] = found
    return op._kept["terms"]


def _few_of(op: LinearOperator, device, sure: bool) -> Callable | None:
    """``few(axis, size, most)`` of a product as passes, of a sum of such, or of one
    for each image of a series."""
    series = type(op) is _Block and (op.iaxis, op.oaxis) == (0, 0)
    if terms := op.terms if series and op.inew and op.onew else _terms(op):
        each = [_few_of(term, device, sure) for _, term in terms]
        how = terms, each, bool(series)
        return None if None in each else functools.partial(_few_terms, *how)
    new = _lattice.stand_in(op, device)
    if sure:
        passes = _composed.by_rules(new, device)
    else:
        passes = _composed.chosen(new, device, torch.complex64)
    if passes is None or new.ishape != op.ishape:
        return None
    return lambda axis, size, most=0: _composed.few(passes, axis, size, device, most)


def _few_terms(
    terms: list[tuple], each: list[Callable], series: bool, axis, size: int, most=0
) -> _Few | None:
    if series and axis == 0:
        return None
    # A budget is kept also where no two of them have the same maps.
    few = [one(axis - series, size, most // len(each)) for one in each]
    if None in few or len({one.axis for one in few}) > 1:
        return None
    made = [(a, one) for (a, _), one in zip(terms, few, strict=True)]
    return _Few(made, series)


class _Few(_Block):
    """A sum, or a series, for a few places: those from ``at(first)`` on."""

    _refilled = True

    def __init__(self, terms: list, series: bool) -> None:
        super().__init__(terms, *((0, 0, True, True) if series else ()))
        self.axis = terms[0][1].axis + series

    def at(self, first: int) -> _Few:
        before: list = []
        for _, term in self.terms:
            term.at(first, before)
            before.append(term)
        return self


class Apart:
    """What makes a series of images as ``ones``, of an image each; ``axis``: the one
    that the images are of what it takes."""

    def __init__(self, ones: list[LinearOperator], axis: int) -> None:
        self.ones, self.axis = ones, axis

    @functools.cached_property
    def block(self) -> _Block | None:
        """The steps of a solver that makes them itself, where every image is in one
        piece on both sides."""
        if self.axis:
            return None
        return _Block([(1.0, one) for one in self.ones], 0, 0, inew=True, onew=True)


def apart(op: LinearOperator, device: torch.device) -> Apart | None:
    """The normal operator of a series of large images on a processor, or the adjoint of
    their encoding, as those of one image each, where they are apart
    (``cost::series_apart``): the coils' images of one image are held in place of all.
    None: as it is.  So is an encoding, whose samples are most of what it takes.
    Times: docs/design/memory-and-streams.md."""
    if device.type != "cpu":
        return None
    kept = op._kept
    if "one by one" not in kept:
        kept["one by one"] = _one_by_one(op)
    return kept["one by one"]


def _one_by_one(op: LinearOperator) -> Apart | None:
    factors = op._factors()
    if len(factors) < 3 or op.__dict__.get("_whole"):
        return None
    plain = [_plain(f)[0] for f in factors]
    if any(getattr(f, "_refilled", False) for f in plain):
        return None  # the pattern of the next frame need not be of this kind
    if any(type(f) is _coils.CoilKernels for f in plain):
        return None  # every image would make the maps from them again
    if op.ishape == op.oshape and adjoint_pair(factors[0], factors[-1]):
        normal, image = op, op.ishape
    else:  # which images are apart is known of the normal operator
        turned = [f.H for f in reversed(factors)]
        image, normal = op.oshape, _product([*factors, *turned])
    points = max(math.prod(f.oshape) for f in factors) // max(image[0], 1)
    if not extension().series_apart(False, points):
        return None
    found = _separate(normal)
    if found is None or not found.whole or found.axes != (0,) or found.copies:
        return None
    if found.stride != torch.empty(found.shape, device="meta").stride():
        return None  # an image is not in one piece
    back, shared = len(image) - found.at, {}
    cuts = [_cut(factors, back, t, 0, shared) for t in range(found.count)]
    if None in cuts:
        return None
    ones = [_product(cut) for cut in cuts]
    return Apart(ones, len(op.ishape) - back)


def _separate(normal: LinearOperator) -> Separate | None:
    factors = normal._factors()
    # What only lays the image out, on either side.
    ends = 0
    while (
        2 * ends + 1 < len(factors)
        and type(factors[-1 - ends]) in (Permute, Reshape)
        and adjoint_pair(factors[ends], factors[-1 - ends])
    ):
        ends += 1
    shape = tuple(normal.ishape)
    view = torch.empty(shape, device="meta")
    for f in reversed(factors[len(factors) - ends :]):
        if type(f) is Permute:
            view = view.permute(f.order)
            continue
        try:
            view = view.view(f.oshape)
        except RuntimeError:  # items along axes that are not neighbours
            return None
    core = factors[ends : len(factors) - ends]
    if len(core) == 1 and type(core[0]) is _Block:
        found = _of_blocks(core[0], view, len(shape))
    else:
        found = _of_product(core, view, len(shape))
    if found is None or found.count < 2:
        return None
    # The axes of the image that the items are.
    stride = torch.empty(shape, device="meta").stride()
    least, most = found.stride[0], found.stride[0] * found.count
    axes = [a for a, n in enumerate(shape) if n > 1 and least <= stride[a] < most]
    if math.prod(shape[a] for a in axes) != found.count:
        return None
    if axes != list(range(axes[0], axes[-1] + 1)):
        return None
    found.axes = tuple(axes)
    found.apart(tuple(n for a, n in enumerate(shape) if a not in axes))
    return found


def _of_blocks(op: _Block, view: torch.Tensor, rank: int) -> Separate | None:
    if (op.iaxis, op.oaxis) != (0, 0) or not (op.inew and op.onew):
        return None
    if any(getattr(f, "_live", None) is not None for _, t in op.terms for f in _all(t)):
        return None
    made: dict[int, LinearOperator] = {}

    def one(first: int, size: int) -> LinearOperator:
        if first not in made:
            a, term = op.terms[first]
            made[first] = term if a == 1 else scaled(a, term)
        return made[first]

    return Separate(view, one, 0, rank)


def _all(op: LinearOperator):
    return (_plain(f)[0] for f in op._factors())


def _of_product(core: list, view: torch.Tensor, rank: int) -> Separate | None:
    """The items of one product, along an axis that every factor leaves alone."""
    if len(core) < 3 or len(core[0].oshape) != view.dim():
        return None
    if any(getattr(_plain(f)[0], "_live", None) is not None for f in core):
        return None
    axis = _rewrite.items(core)  # ProductIntoItems in NormalRules.cpp
    if axis is None or view.shape[axis] < 2:
        return None
    back = view.dim() - axis  # counted from the end, where coils do not count
    some = _cut(core, back, 0, 0)
    if some is None:
        return None
    order = (axis, *(a for a in range(view.dim()) if a != axis))
    shared: dict = {}
    made: dict[tuple, LinearOperator] = {}
    copies = any(map(_copied, some, core))

    def one(first: int, size: int) -> LinearOperator:
        if (first, size) in made:
            return made[first, size]
        new = _product(_cut(core, back, first, size, shared))
        if not copies:  # with its plans, for the next solve
            made[first, size] = new
        return new

    found = Separate(view.permute(order), one, axis, rank)
    found.whole, found.copies = True, copies
    return found


def _copied(new: LinearOperator, old: LinearOperator) -> bool:
    """Whether the weights of a factor are not read where the old one has them."""
    new, old = _plain(new)[0], _plain(old)[0]
    if type(old) not in (Coils, Sampling, Diagonal, Mix):
        return False
    a, b = (as_given(f).untyped_storage().data_ptr() for f in (new, old))
    return a != b


def _cut(
    core, back: int, first: int, size: int, shared: dict | None = None
) -> list | None:
    """The factors for ``size`` items from ``first`` on, or for that one without
    its axis, the ``back``-th from the end.  ``shared`` keeps those that are the
    same for all items."""
    shared, made, out = {} if shared is None else shared, {}, []
    for f in core:
        g, adjoint = _plain(f)
        key = id(g.__dict__)
        new = made.get(key) or shared.get((key, size))
        if new is None:
            new, own = _less(g, back, first, size)
            if new is None:
                return None
            if own:
                made[key] = new
            else:
                shared[key, size] = new
        out.append(new.H if adjoint else new)
    return out


def without_ones(op: LinearOperator, device, dtype) -> LinearOperator | None:
    """``op`` on images without their axes of length 1 between two views, or None where
    it has none, or no kernel in one piece without them.  Kernels are found by the axes
    of a product: frames of 1 x 256 x 256 had none, and those of 256 x 256 have."""
    factors = op._factors()
    if len(factors) < 2 or op.__dict__.get("_whole") or live(op):
        return None
    turned = [axes for f in factors if (axes := _transformed(f))]
    if not turned:
        return None
    shapes = [s for f in factors for s in (f.ishape, f.oshape)]
    ones = [
        back
        for back in range(1, min(map(len, shapes)) + 1)
        if all(s[-back] == 1 for s in shapes)
    ]
    if not ones or any(set(axes) <= set(ones) for axes in turned):
        return None
    fewer = factors
    for back in reversed(ones):
        fewer = _cut(fewer, back, 0, 0)
        if fewer is None:
            return None
    core = _product(fewer)
    if not _apply._there(core, device, dtype):
        return None
    there, back = Reshape(core.ishape, op.ishape), Reshape(op.oshape, core.oshape)
    made = _product([back, *fewer, there])
    made._kept["parts"] = _Always([there, core, back])  # slabs are of the product alone
    return made


class _Always(dict):
    """The same parts for every device and precision."""

    def __init__(self, parts: list[LinearOperator]) -> None:
        self.parts = parts

    def __contains__(self, key) -> bool:
        return True

    def __missing__(self, key) -> list[LinearOperator]:
        return self.parts


def _transformed(f: LinearOperator) -> list[int]:
    """The axes that ``f`` transforms, from the end."""
    g = _plain(f)[0]
    return [len(g.ishape) - a for a in g.axes] if type(g) is FFT else []


def _less(f: LinearOperator, back: int, first: int, size: int):
    """``f`` for these items, and whether it is another for others; None for a
    kind of factor that has no form for them.  That it leaves them apart is known
    (ProductIntoItems in NormalRules.cpp)."""

    def fewer(shape) -> tuple[int, ...]:
        at = len(shape) - back
        return (*shape[:at], *((size,) if size else ()), *shape[at + 1 :])

    def taken(w: torch.Tensor, at: int) -> tuple[torch.Tensor, bool]:
        if at < 0:
            return w, False
        own = w.shape[at] > 1 and w.stride(at) != 0 and not alike
        if size == 0:
            return w.select(at, first if own else 0), own
        return (w.narrow(at, first, size) if own else w.narrow(at, 0, 1)), own

    at = len(f.ishape) - back
    # Weights may have been written out along such an axis since.
    alike = len(f.oshape) - back in f.__dict__.get("_constant", ())
    if type(f) is FFT:
        axes = [a - (size == 0 and a > at) for a in f.axes if size or a != at]
        return FFT(fewer(f.ishape), axes=axes, centred=f.centered), False
    if type(f) is Pad:
        return Pad(fewer(f.ishape), fewer(f.oshape), corner=f.corner), False
    if type(f) is _coils.CoilKernels and back <= len(f.spatial):
        return None if size else _coils.kernels_at(f, back, first), False
    if type(f) is _coils.CoilKernels:
        return _coils.coils_of(_coils.maps_of(f), fewer(f.ishape)), False
    if type(f) is _coils.Served and not f.pairs:
        w, _ = taken(as_given(f), len(f.weights.shape) - back)
        return _coils.Served(w, f.rank, None, fewer(f.ishape)[1:]), False
    if type(f) is Coils:
        w = as_given(f)
        for d in f._constant:  # the maps have all of the output's axes
            w = w.narrow(d, 0, 1)
        if f.pairs:
            w = w.view(torch.int32)  # both parts of an entry in one
            w = w.reshape(w.shape[:-1])
        w, _ = taken(w, w.dim() - back)
        if not f.pairs:
            return Coils(w, fewer(f.ishape)), False
        return _pairs_of(w, fewer(f.ishape)), False
    if type(f) in (Sampling, Diagonal):
        w = _once(as_given(f))  # a mask stays small, alike along the readout
        if f.pairs:
            return None, False
        w, own = taken(w, w.dim() - back)
        half = torch.bfloat16 if w.dtype == torch.bfloat16 else None
        new = type(f)(w, fewer(f.ishape), storage=half)
        if own and "_spread" in new.__dict__:
            new._spread.brief = True  # there is one for each item
        return new, own
    if type(f) is Mix and not f.runs:
        if at == f.axis:
            return None, False
        w, places = f.weights, f.places
        if places is not None:
            places, own = taken(places, places.dim() - back)
        else:
            along = w.dim() - back  # behind the matrix, or it is alike there
            w, own = taken(w, along if along >= 2 - f.packed else -1)
        shape = fewer(f.ishape)
        if places is not None and not own:
            places = places.expand(shape[len(shape) - places.dim() :])
        axis = f.axis - (size == 0 and at < f.axis)
        how = {"axis": axis, "packed": f.packed, "places": places}
        how["mirrored"] = f.mirrored
        return Mix(w, shape, **how), own
    return None, False


def _pairs_of(maps: torch.Tensor, image) -> Coils:
    """The maps of ``image``, each entry's two bfloat16 parts as one int32: as
    they are, where ``storage=`` would round them once more, in a copy."""
    maps = maps.contiguous()
    made = Coils(torch.empty(1, device="meta").expand(maps.shape), image)
    made.pairs = True
    made.weights = maps.unsqueeze(-1).view(torch.bfloat16)
    made.__dict__.pop("_spread", None)
    return made


def without(prior, found: Separate):
    """``prior`` on images without the axes of the items; None where it looks
    along them, or that is not known."""
    from ._places import _axes

    axes, rank = _axes(prior), found.rank
    if axes is None or any(a % rank in found.axes for a in axes):
        return None
    rest = [a for a in range(rank) if a not in found.axes]
    other = prior.moved((*found.axes, *rest))
    if other is None:
        return None
    for name in other._named:
        if getattr(other, name) is not None:
            less = tuple(a - len(found.axes) for a in getattr(other, name))
            setattr(other, name, less)
    return other


def _beside(prior, at: int):
    """A prior on several items: ``without`` its axes, on an image with one more,
    the ``at``-th."""
    other = copy.copy(prior)
    for name in other._named:
        if getattr(other, name) is not None:
            setattr(other, name, tuple(a + (a >= at) for a in getattr(other, name)))
    return other


def size(b: torch.Tensor, tol: float) -> float:
    """The norm of the right-hand side, for ``limit``."""
    return float(torch.linalg.vector_norm(b.detach())) if tol > 0 else 0.0


def limit(parts, first: int, tol: float, whole: float, b: torch.Tensor) -> float:
    """The tolerance of the part starting at ``first``, so that the committed
    parts together are as far off as one solve to ``tol``; ``whole`` is ``size`` of all.
    Python writes the final, widened part over the preceding overlap, so the
    preceding part commits only its prefix. Its full local norm still bounds
    the residual of that prefix."""
    last = parts.count - parts.size
    committed = min(parts.size, last - first) if first < last else parts.size
    own = size(b, tol)
    return tol * math.sqrt(committed / parts.count) * whole / own if own > 0 else tol


class Items:
    """The solve of ``size`` items after another; as ``_places.Places``."""

    maps, phase = None, None

    def __init__(
        self,
        found,
        priors,
        b,
        device,
        size: int,
        applications: int,
        held=4,
        terms=(),
        *,
        flat=None,
    ) -> None:
        from ._places import replay

        self.found, self.priors, self.b, self.device = found, priors, b, device
        self.count, self.size, self.terms = found.count, size, terms
        self.applications, self.held = applications, held
        inner = found.inner
        #: One item goes without its axis.
        self.part = (
            inner if size == 1 else (*inner[: found.at], size, *inner[found.at :])
        )
        #: The axis of the items in what ``of`` gives.
        self.axis = 0 if size == 1 else found.at
        self.like = b.new_empty(1, device=device).expand(self.part)
        self._replay = replay(priors)
        self._own: list | None = None
        self.lock = threading.Lock()  # one solve at a time has the vectors
        if flat is None:
            flat = _lying(found, size, cpu=device.type == "cpu")
        self.flat = types.SimpleNamespace(**flat, fill=lambda *_: None)
        # What a budget leaves beside the solver's vectors is for maps that are made.
        budget = _stream.given_budget()
        most = 2**62
        if budget is not None:
            most = max(0, budget - int(8 * held * size * math.prod(inner)))
        #: One operator for all parts, told which they are.
        self.few = found.few and found.few(size, most if applications > 1 else 0)

    def vectors(self) -> list[torch.Tensor]:
        """The vectors of a linear solve, the same for all: x and r, and p and q
        where it is not taken apart further."""
        if self._own is None:
            how, count = {"memory_format": torch.contiguous_format}, 4
            if self.places is not None:
                count = 2
            self._own = [torch.empty_like(self.like, **how) for _ in range(count)]
        return self._own

    @functools.cached_property
    def places(self):
        """How the solve of an item goes a few places at a time, in the
        memory of one for all items: they share their maps, and ``between`` (the
        pattern, or the matrices) is copied in when an item's turn comes."""
        from . import _places

        if self.size > 1 or self.few is not None:
            return None
        # Along an axis that every item is alike along: a frame without samples is
        # alike along all, and the first frame's need not be the next one's.
        for axis in (2, 1, 0):
            flat = _layout._flat(self.at(0), (axis,))
            rest = range(1, self.count)
            if flat and all(_layout._flat(self.at(i), (axis,)) for i in rest):
                break
        else:
            return None
        self._axis = axis
        one = _product(self.at(0)._factors())  # not the one that others may use
        flat = one.__dict__["_apart"] = copy.copy(flat)
        flat.between, flat._few = flat.between.clone(), {}
        times = self.applications * self.count
        given = self.like, self.device, times, self.held, self.terms
        few = _places.plan(one, self.priors, *given, items=False)
        if few is not None:
            own = (_layout._flat(self.at(i), (axis,)).between for i in rest)
            if not all(torch.equal(w, flat.between) for w in own):
                for f, _ in map(_plain, few.normal._factors()):
                    if type(f) in (Diagonal, Mix):  # in slabs of coils as well
                        f._refilled = True
        return few

    def turn(self, first: int) -> None:
        """``places`` for the item ``first``."""
        between = _layout._flat(self.at(first), (self._axis,)).between
        self.places.between.copy_(between)

    def at(self, first: int) -> LinearOperator:
        """The operator of the items from ``first`` on, until the next are asked for."""
        if self.few is not None:
            return self.few.at(first)
        return self.found.one(first, 0 if self.size == 1 else self.size)

    def starts(self) -> list[int]:
        """The last part begins earlier and not all of it is new."""
        last = self.count - self.size
        return [*range(0, last, self.size), last]

    def of(self, x: torch.Tensor, first: int) -> torch.Tensor:
        """The items of ``x`` from ``first`` on, as they lie there, in the order of
        the axes of ``part``."""
        few = self.found.view(x).narrow(0, first, self.size)
        return few.movedim(0, self.axis)

    def _bring(self, x: torch.Tensor | None, first: int) -> torch.Tensor | None:
        if x is None:
            return None
        part = self.of(x.contiguous(), first)
        return part.reshape(self.part).to(self.device)

    def largest(self, value: Callable) -> float:
        """The largest of ``value(normal, b)`` over the items."""
        return max(value(self.at(i), self._bring(self.b, i)) for i in self.starts())

    def solve(self, run: Callable, x0=None, tol: float = 0.0, stack=None):
        """The image, from ``run(normal, b, priors, x0, tol)`` of every part."""
        given = self.b[None] if stack is None else stack
        apart = self.count % self.size == 0  # no item is solved for twice
        if ours := isinstance(x0, list):  # nobody else holds it
            x0 = x0.pop().reshape(given.shape)
        elif x0 is not None and stack is None:
            x0 = x0[None]
        out = x0
        if not (ours and apart):
            out = torch.empty_like(given, memory_format=torch.contiguous_format)
        for i, whole in enumerate(given):
            all_ = size(whole, tol)
            for first in self.starts():
                self._replay()
                b = self._bring(whole, first)
                start = None if x0 is None else self._bring(x0[i], first)
                own = limit(self, first, tol, all_, b)
                x = run(self.at(first), b, self.priors, start, own)
                into = self.of(out[i], first)
                into.copy_(x.reshape(into.shape))
        return out[0] if stack is None else out


def _lying(found: Separate, size: int, *, cpu=True) -> dict | None:
    """For the loop in C++ over parts of ``size`` items: the items, then what lies
    beside them in as few axes as it can be written, with the strides of these in the
    whole image (``far``) and in a part (``near``). An operator may have them in another
    order than the image: slices excited together before the coefficients of each. None:
    they are too many."""
    native = getattr(extension(), "frame_layout", None) if cpu else None
    if native is not None:
        layout = native(found.shape, tuple(found.stride), found.at, size)
        if layout is None:
            return None
        image, far, near = layout
        return {"image": image, "far": far, "near": near}
    # Wheels with the previous host extension.
    inner, at = found.inner, found.at
    part = (*inner[:at], size, *inner[at:])
    near = list(torch.empty(part, device="meta").stride())
    own, beside = near.pop(at), []
    for n, whole, few in zip(inner, found.stride[1:], near, strict=True):
        if n == 1:
            continue
        if beside and beside[-1][1:] == (n * whole, n * few):
            n *= beside.pop()[0]
        beside.append((n, whole, few))
    if len(beside) > 3:
        return None
    if len(beside) < 2:  # the second axis is one where an item is in one piece
        one = beside[0] if beside else (1, 1, 1)
        beside = [(1, 0, 0), one] if one[1] == 1 else [one, (1, 0, 0)]
    image, far, near = zip(*beside, strict=True)
    far, near = (found.stride[0], *far), (own, *near)
    return {"image": (found.count, *image), "far": far, "near": near}


def _seen(priors: Sequence, terms: Sequence[Gradient], rank: int) -> set[int] | None:
    """The axes of the image that priors and finite differences look along; None: not
    known."""
    from ._places import _axes

    each = [*map(_axes, priors), *(g.axes for g in terms)]
    return None if None in each else {a % rank for axes in each for a in axes}


def plan(
    normal,
    priors: Sequence,
    b: torch.Tensor,
    device,
    applications: int,
    vectors: float,
    terms: Sequence[Gradient] = (),
    sure: bool = False,
) -> Items | None:
    """How to solve for one item after another, or None; see ``_places.plan``, and
    ``by_passes`` for ``sure``."""
    from . import _places

    device = _stream._device(device)
    found, seen = separate(normal), None
    # Not timed on a card yet: there only where places are asked for.
    if device.type == "cpu" or (found is None and _places._asked() > 0):
        seen = _seen(priors, terms, b.dim())
    how = priors, b, device, applications, vectors, terms
    if seen is not None and (found is None or _plain_items(found)):
        # Of frames with a pattern each, all go through a few places along the readout:
        # those are smaller than a frame, and lie in a cache.  Ten steps of conjugate
        # gradients, ms: 4 threads, 20 of 24 x 128^2, 6 coils 424 for 941, 4 of 128^3, 4
        # coils 384 for 393; 2 threads, 8 of 160^2 x 64, 4 coils 1450 for 2765.
        sure = sure or found is not None or bool(_terms(normal))
        few = by_passes(normal, device, seen, sure)
        if found is None:
            found = few
        elif few is not None and few.axes != found.axes and few.count > found.count:
            if (made := _planned(few, *how)) is not None:
                return made
    return None if found is None else _planned(found, *how)


def _plain_items(found: Separate) -> bool:
    """Whether an item is a plain Cartesian product, for which the general passes are as
    fast as any other way on a processor."""
    flat = _layout._flat(found.one(0, 0))
    return type(flat) is _layout.Flat


def _planned(
    found: Separate, priors, b, device, applications: int, vectors: float, terms
) -> Items | None:
    from . import _places

    if priors or terms:  # they know the image's axes, and those it has left
        rest = tuple(n for a, n in enumerate(b.shape) if a not in found.axes)
        # In their order too: two of one length may have changed places.
        near = [s for s, n in zip(found.stride[1:], found.inner, strict=True) if n > 1]
        if rest != found.inner or near != sorted(near, reverse=True):
            return None
    priors = [without(p, found) for p in priors]
    if any(p is None for p in priors):
        return None
    if any(a in found.axes for g in terms for a in g.axes):
        return None
    card = device.type == "cuda"
    solve = card, torch.get_num_threads(), applications
    budget = _stream.budget(device) if card else 0
    # A sum however small: 96^3, 6 coils, 3 shots with a phase each, 4 threads, ten
    # steps: 184 ms for 330 of the whole.
    most = math.inf if found.summed else float(vectors)
    size = extension().items(
        *(found.count, math.prod(found.inner), found.whole, found.few is not None),
        *((*solve, most, budget), _places._asked()),
    )
    flat = _lying(found, size, cpu=device.type == "cpu") if size else None
    if flat is None:
        return None
    if size > 1:
        priors = [_beside(p, found.at) for p in priors]
    inner, at = found.inner, found.at
    part = inner if size == 1 else (*inner[:at], size, *inner[at:])
    kept = [a for a in range(b.dim()) if a not in found.axes]
    terms = [
        Gradient(part, [a + (size > 1 and a >= at) for a in axes], g.scales)
        for g in terms
        for axes in ([kept.index(a) for a in g.axes],)
    ]
    return Items(
        found, priors, b, device, size, applications, vectors, terms, flat=flat
    )


class Turns:
    """What the loop in C++ is given for the parts of ``items``, in the arrays of
    ``pool``: an operator each, as programs made when they are first asked for,
    which share their intermediate arrays since they never run at the same time;
    or one solve that goes a few places at a time, filled for each."""

    def __init__(self, items: Items, pool) -> None:
        self.items, self.pool = items, pool
        self._made: dict = {}
        self._structs: dict = {}
        self._room: list[int] | None = None  # the intermediate arrays
        if items.places is not None:
            self.program = _native.Apart(items.places, pool)
            self.first = _native._Program(None, pool.pointers())
        else:
            self.program = self._at(0)
            self.first = self.program.struct()

    def _at(self, first: int):
        first = 0 if self.items.few is not None else first
        if first not in self._made:
            if self.items.found.copies:  # of one part at a time
                self._made.clear()
                self._structs.clear()
            pool, before = self.pool, len(self.pool.buffers)
            pool.free = list(self._room or ())
            program = _native.Program(self.items.at(first), pool)
            self._room = [*(self._room or ()), *range(before, len(pool.buffers))]
            self._made[first] = program
        return self._made[first]

    def start(self, system) -> None:
        if self.items.places is not None:
            system.parts = ctypes.pointer(self.program.parts)

    def turn(self, system, first: int) -> None:
        """``system`` is that of the items from ``first`` on."""
        if self.items.places is not None:
            self.items.turn(first)
            return
        program = self._at(first)
        if self.items.few is not None:
            self.items.few.at(first)
            first = 0
        if first not in self._structs:  # the solver's arrays are all there now
            self._structs[first] = program.struct()
        system.normal = ctypes.pointer(self._structs[first])
