"""A solve taken apart into places that have nothing to do with one another.

Where a pattern is alike along the readout (``_layout.py``) and no prior looks
across it, every place along the readout is a problem of its own: the encoding,
the coil maps, the prior and the solver's vectors.  So all iterations run on a
few places before the next ones are looked at, and the solver's vectors, the
operator's working memory and the maps in the solve's order are those of a few
places, whatever the size of the volume.  On a card these are as many as fill a
kernel; the maps, the data and the image may stay in host memory and cross once
in a solve, not once in an iteration.  On a processor the passes inside still
follow one another a place at a time (``runtime/cpu/sweep.h``).

FISTA goes through the same iterates as on the whole volume.  Conjugate
gradients choose their steps for the places at hand, so that after as many
iterations the residual functional is at most that of the whole: the best
polynomial for every part is no worse than one for all.  A tolerance is shared
out so that the parts together meet it.

The same idea along one axis by hand: Anderson, Tamir et al., arXiv 1809.04195,
section IV; BART's users, who transform the readout and loop over it.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import functools
import math
import os
import threading
import types
from collections.abc import Callable, Sequence

import torch

from . import _choices, _items, _lattice, _layout, _native, _stream
from ._apply import _leading
from ._call import extension
from ._linop import Gradient, LinearOperator


def _asked() -> int:
    """``MRLANG_PLACES``: 0 never, 1 by the rule, more: so many at a time; or -1."""
    asked = os.environ.get("MRLANG_PLACES", "")
    return int(asked) if asked.isdigit() else -1


def _axes(prior) -> tuple[int, ...] | None:
    """The axes along which a prior looks from one voxel to another; None where
    that is not known, or its weight has a value for every voxel."""
    from . import priors  # made on top of the solvers

    known = (
        *(priors.L1, priors.L2, priors.NonNegative, priors.Wavelet),
        *(priors.TotalVariation, priors.TotalGeneralizedVariation),
    )
    given = [v for v in vars(prior).values() if torch.is_tensor(v)]
    if type(prior) not in known or any(v.numel() != 1 for v in given):
        return None
    return (*getattr(prior, "axes", ()), *getattr(prior, "joint_axes", ()))


def _weighed(prior, shape: Sequence[int]):
    """A moved prior as it is to be on a few places of an image of ``shape``: the
    weight of locally low rank follows the number of blocks, which stays that of the
    whole image."""
    from . import priors

    if type(prior) is priors.Average:
        return priors.Average(*(_weighed(p, shape) for p in prior.priors))
    if type(prior) is not priors.LocallyLowRank or torch.is_tensor(prior.weight):
        return prior
    few = copy.copy(prior)
    few.scaled, few.weight = False, prior._grid(shape)[2]
    return few


def images(normal, priors: Sequence, b: torch.Tensor) -> torch.Tensor | None:
    """``b`` as images of ``normal`` one after another, where it has more axes
    in front (frames, repetitions) and no prior looks from one to the next: then
    every image is a problem of its own.  None otherwise."""
    if not isinstance(normal, LinearOperator) or not b.numel():
        return None
    if _leading(normal, b) is None:
        return None
    rank = len(normal.ishape)
    for p in priors:
        axes = _axes(p) if hasattr(p, "prox") else None
        # An axis counted from the front is one of the stack.
        if axes is None or not all(-rank <= a < 0 for a in axes):
            return None
    return b.reshape(-1, *normal.ishape)


def first(stack, b: torch.Tensor, x0):
    """What a solve of ``images`` is planned for: one of them, how many there are, and
    the starts of all; or ``b`` alone, where there is no stack."""
    if stack is None:
        return b, 1, x0
    if isinstance(x0, list):
        x0 = [x0.pop().reshape(stack.shape)]
    elif x0 is not None:
        x0 = x0.expand(b.shape).reshape(stack.shape)
    return stack[0], len(stack), x0


def generators(priors: Sequence) -> list[torch.Generator]:
    """Those that the priors draw their random shifts from."""
    from .priors import Average

    found = []
    for p in priors:
        if type(p) is Average:
            found += generators(p.priors)
        else:
            found.append(getattr(getattr(p, "denoiser", p), "_generator", None))
    return [g for g in found if g is not None]


def replay(priors: Sequence) -> Callable[[], None]:
    """Sets the random shifts of the priors back to where they are now: they are
    those of one run, for every part and image."""
    drawn = [(g, g.get_state()) for g in generators(priors)]

    def back() -> None:
        for g, state in drawn:
            g.set_state(state)

    return back


def each(run: Callable, priors: Sequence, stack, x0=None) -> torch.Tensor:
    """``run(b, x0)`` of every image of a stack."""
    if isinstance(x0, list):  # nobody else holds it: read before it is written
        out = x0 = x0.pop()
    else:
        out = torch.empty_like(stack, memory_format=torch.contiguous_format)
    back = replay(priors)
    for i, b in enumerate(stack):
        back()
        out[i] = run(b, None if x0 is None else x0[i])
    return out


def plan(
    normal,
    priors: Sequence,
    b: torch.Tensor,
    device,
    applications: int,
    vectors: float,
    terms: Sequence[Gradient] = (),
    items: bool = True,
    turns: bool = False,
) -> Places | _items.Items | None:
    """How to solve for a few places at a time on ``device``, with ``vectors``
    arrays like the image held by the solver; None to solve for all at once.
    ``terms``: what a linear solve has beside ``normal`` (``within``).  ``items``:
    or for a few frames, each with an operator of its own (``_items.py``).  ``turns``:
    a solve of all at once may turn the arrays where they lie (``_layout.Lending``)."""
    asked = _asked()
    if b.dtype != torch.complex64 or not extension().may_part(applications, asked):
        return None
    if not isinstance(normal, LinearOperator) or normal.ishape != tuple(b.shape):
        return None
    device = _stream._device(device)
    inner, real, weight = _layout.about_image(normal)
    card, found = device.type == "cuda", None
    flat = _layout._flat(inner)
    if flat is None and card:  # a sum goes by the rule of its factors on a processor
        flat = _layout.several(inner)
    # The general passes of a processor go by places too, by a rule of the factors.
    plain = type(flat) is _layout.Flat and flat.kernels is None
    if items and (flat is None or (plain and not card)):
        how = device, applications, vectors, terms, plain
        few = _items.plan(normal, priors, b, *how)
        if few is not None or flat is None:
            return few
    if flat is None:
        return None
    here = card and b.device == device
    folds = here and flat.kernels is None and flat.maps.device == device
    folds = folds and _layout.folded(normal, device)
    # Along another axis where the products are faster so and nothing looks across it.
    flats = [f for f in (_layout.places(inner, device), flat) if f is not None]
    budget = _stream.budget(device) if card else 0
    rank, seen = b.dim(), [_layout._bits(g.axes, b.dim()) for g in terms]
    solve = card, torch.get_num_threads(), applications, float(vectors), budget
    while flats and found is None:
        k, size = extension().places(
            tuple(f.said(weight is not None, folds) for f in flats),
            tuple(_layout.looks(p, rank) for p in priors),
            tuple(seen),
            solve,
            *(asked, _layout._asked(_layout.ORDERED)),
        )
        if not size:
            return None
        flat = flats.pop(k)
        found = [_layout.moved(p, flat.order) for p in priors]
        if any(p is None for p in found):  # another order may do
            found = None
    if found is None:
        return None
    here = here and asked < 0
    how = weight is not None, device, turns
    if here and not _faster(normal, flat, solve, size, *how):
        return None
    priors = [_weighed(p, flat.image) for p in found]
    terms = [_turned(g, flat.order, b.shape) for g in terms]
    few = Places(flat, priors, b, device, size, real, weight)
    few.held = vectors
    few.terms = [Gradient(few.like.shape, g.axes, g.scales) for g in terms]
    return few


def _faster(
    normal, flat, solve, size: int, phased: bool, device, turns: bool = False
) -> bool:
    """Whether a card takes less time, or less memory in about the same, for ``size``
    places after others than for the whole image as it lies: by the seconds that a
    product takes either way (runtime/common/arrange.h)."""
    several = type(flat) is _layout.Several
    one = flat.terms[0][1] if several else flat
    if one.kernels is not None or one.maps.device != device:
        return True  # the maps are made for a few places, or cross once in a solve
    kept, key = normal._kept, ("places", size, str(device))
    if key not in kept:
        inner = _layout.about_image(normal)[0]
        terms = [t for _, t in inner.terms] if several else [inner]
        few = flat.around(flat.room(size, "meta"), flat.between)
        few = [t for _, t in few.terms] if several else [few]
        whole = [_layout.weighted(t)[0] for t in terms]
        whole = [_lattice.stand_in(t, device) for t in whole]
        kept[key] = [
            sum(_choices.predicted(op, "lines", device, queued) for op in ops)
            for ops, queued in ((whole, False), (few, False), (few, True))
        ]
    whole, few, queued = kept[key]
    few += (-(-flat.image[0] // size) - 1) * queued
    return extension().apart_on_card(
        flat.said(phased),
        solve,
        *(whole, few, size, one.maps.numel() * one.maps.element_size()),
        *(len(flat.terms) if several else 1, _choices.machine(device).memory),
        turns,
    )


class _Alone:
    """A product on its own on a processor, a few places after others (``each`` in
    runtime/solvers.h)."""

    #: What all of them work in, one at a time: nothing stays there between two parts.
    _room = torch.empty(0, dtype=torch.uint8)
    lock = threading.Lock()

    def __init__(self, flat, size: int, real, weight) -> None:
        self.count = flat.count
        maps, image = flat.room(size, "meta"), (size, *flat.image[1:])
        arrays = [(maps.shape, maps.dtype), *[(image, torch.complex64)] * 2]
        sizes = [math.prod(shape) * dtype.itemsize for shape, dtype in arrays]
        ends = [0]
        for some in sizes:
            ends.append(-(-(ends[-1] + some) // 64) * 64)
        if len(_Alone._room) < ends[-1]:
            _Alone._room = torch.empty(ends[-1], dtype=torch.uint8)
        self._own = _Alone._room
        room, *vectors = (
            self._own[at : at + some].view(dtype).view(shape)
            for at, some, (shape, dtype) in zip(ends, sizes, arrays, strict=False)
        )
        normal = flat.around(room, flat.between)
        normal._whole = True
        if real is not None:
            normal = _layout.real_around(normal, room.device)
            normal._whole = True
        self._pool = _native.Pool(vectors)
        self._program = _native.Program(normal, self._pool)
        self._struct = self._program.struct()
        few = types.SimpleNamespace(flat=flat, maps=room, phase=weight)
        few.size, few.count = size, flat.image[0]
        self._each = _native.Each(
            _native.parts_of(few, self._pool), ctypes.addressof(self._struct)
        )
        self._each.kind = _native.EACH_PRODUCT

    def there(self) -> bool:
        """Whether the arrays are still those that the kernels were given."""
        return self._own is _Alone._room

    def run(self, x: torch.Tensor, out: torch.Tensor, add: bool) -> None:
        self._each.b, self._each.x = x.data_ptr(), out.data_ptr()
        self._each.started = int(add)
        _native._run("each", self._pool, self._each)


def alone(op: LinearOperator, x: torch.Tensor, out=None, add=False):
    """``op(x)`` of a normal operator and an image as it lies on a processor, a few
    places at a time in the order that suits the kernels; None to run it as it is
    written.  A solve has all its arrays in that order (``_layout.plan``); a step of a
    network, or of a loop in PyTorch, has a product to itself.  ``out``, ``add``: see
    ``_apply._run``."""
    with _alone(op, x.device) as made:
        if made is None:
            return None
        x = x.contiguous()
        if out is None or not out.is_contiguous() or out.dtype != x.dtype:
            out, add = torch.empty_like(x), False
        made.run(x, out, add)
        return out


def alone_in_solves(op: LinearOperator, device, series: bool = False) -> bool:
    """Whether a solver that has its arrays as they lie takes this product so too.  Not
    that of its only image, whose kernel does part of the solver's sums meanwhile;
    that of one of a ``series`` does not."""
    with _alone(op, device) as made:
        return made is not None and (series or made.count > 1)


@contextlib.contextmanager
def _alone(op: LinearOperator, device):
    """The ``_Alone`` of ``op``, or None: one at a time works in the arrays."""
    from ._algebra import _Block

    if len(op.ishape) < 3:  # _made_alone needs a Flat or a sum of Flats.
        yield None
        return
    asked, factors = _asked(), op._factors()
    if type(op) is _Block and (op.iaxis, op.oaxis) == (None, None):  # a sum
        factors = [f for _, term in op.terms for f in term._factors()]
    laid = any(op.__dict__.get(k) for k in ("_whole", "_in_lines", "_no_passes"))
    normal = device.type == "cpu" and op.ishape == op.oshape and len(factors) >= 5
    seen = _layout._written(factors) if asked and normal and not laid else None
    if seen is None or not _Alone.lock.acquire(blocking=False):
        yield None
        return
    try:
        budget = _stream.given_budget() or 0
        key = "alone", torch.get_num_threads(), asked, budget
        was, made = op._kept.get(key, (None, None))
        if was != seen or (made is not None and not made.there()):
            made = _made_alone(op, asked, budget)
            if made is not None and asked < 0 and not _pays(op, made, device):
                made = None
            op._kept[key] = seen, made
        yield made
    finally:
        _Alone.lock.release()


def _pays(op: LinearOperator, made: _Alone, device) -> bool:
    """Whether a product is faster a few places at a time than the best way through all
    of it: timed once where there is patience for it, otherwise by the rule, which
    says so."""
    from . import _apply, _choices, _composed

    whole = _composed.chosen(op, device, torch.complex64)
    choice = op._kept.get(("choice", device))
    if choice is None or "rules" not in choice:  # nothing to choose from, or forced
        return True
    if whole is None and (parts := _composed.kernels_of(op, device)) is None:
        return True

    def runs():
        ends = 8 * math.prod(op.oshape)
        x = _choices.example(op.ishape, torch.complex64, device, ends)
        if x is None:
            return None
        out = torch.empty(op.oshape, dtype=torch.complex64)
        if whole is None:
            other = functools.partial(_apply._run, parts, x)
        else:
            other = functools.partial(whole._apply_native, x, out)
        return {"places": lambda: made.run(x, out, False), "whole": other}

    costs = {"places": choice["rules_s"], "whole": 1.1 * choice["rules_s"]}
    case = _composed.case_of(op), choice["rules"], choice["selected"]
    return _choices.pick("alone", case, costs, runs, device) == "places"


def _made_alone(op: LinearOperator, asked: int, budget: int) -> _Alone | None:
    inner, real, weight = _layout.about_image(op)
    flat = _layout._flat(inner) or _layout.several(inner)
    if not isinstance(flat, _layout._Again):  # lines of echo trains hold more than maps
        return None
    # By the general passes as well (``places`` in any.cu), for one product.
    if asked < 0 and type(flat) is _layout.Flat:
        return None
    flat = flat.way() if isinstance(flat, _layout.Several) else flat
    size = extension().alone_at_once(
        *(flat.image[0], flat.image[-2:], flat.coils, flat.count),
        *(torch.get_num_threads(), budget, asked if asked > 1 else 0),
    )
    return _Alone(flat, size, real, weight) if size else None


def _turned(g: Gradient, order, shape) -> Gradient:
    """Finite differences of an image whose axes are in ``order``."""
    axes = [order.index(a) for a in g.axes]
    return Gradient([shape[a] for a in order], axes, g.scales)


def within(normal, G: Sequence, b: torch.Tensor, device, iters: int):
    """How the linear solve ``normal + rho sum_j G_j^H G_j`` of a step runs beside
    priors that keep the image as it is: a few places at a time, or all of them
    in the order of the axes that suits the products; None to leave it alone."""
    terms = [g for g in G if g is not None]
    if any(type(g) is not Gradient for g in terms):
        return None
    if terms and _native.grid(tuple(b.shape), *terms) is None:
        return None
    few = plan(normal, [], b, device, iters, 4, terms)
    if few is None and _asked() and torch.device(device).type == "cpu":
        laid = _layout.plan(normal, [_Term(g) for g in terms], b, device, iters)
        few = laid and Turned(laid[0], [p.g for p in laid[1]], b)
    return few


class _Term:
    """Stands for a prior with these finite differences (``_layout.plan``)."""

    def __init__(self, g: Gradient) -> None:
        self.g = g

    def moved(self, order) -> _Term:
        return _Term(_turned(self.g, order, self.g.ishape))

    def transform(self, shape) -> Gradient:
        return self.g


class _Solve:
    """The arrays of a linear solve of its own, inside another solver."""

    #: What it has beside the normal operator: finite differences.
    terms: Sequence[Gradient] = ()
    phase, _own = None, None
    #: How many arrays like the image the solver holds.
    held: float = 4

    def vectors(self) -> list[torch.Tensor]:
        """The vectors x, r, p and q, the same for all solves."""
        if self._own is None:
            how = {"memory_format": torch.contiguous_format}
            self._own = [torch.empty_like(self.like, **how) for _ in range(4)]
        return self._own


class Turned(_Solve):
    """All places at once, but with the axes in the order of a ``_layout.Order``:
    the maps are those of its operator."""

    def __init__(self, laid, terms, b: torch.Tensor) -> None:
        self.normal, self.terms, self.maps = laid.normal, terms, None
        self._laid = laid  # the operator's maps last as long as it does
        shape = tuple(b.shape)
        image = tuple(shape[a] for a in laid.order)
        self.flat = types.SimpleNamespace(
            order=laid.order, shape=shape, image=image, fill=lambda *_: None
        )
        self.size = self.count = image[0]
        self.like = b.new_empty(1).expand(image)
        self.lock = threading.Lock()


class Places(_Solve):
    """The operator and the priors for ``size`` places, and what fills them.
    ``real``: the ``RealPart`` on either side of the operator, if the image is real.
    ``weight``: of the image, before the encoding; it goes into the maps of the places
    at hand."""

    def __init__(
        self, flat, priors, b, device, size: int, real=None, weight=None
    ) -> None:
        self.flat, self.priors, self.b, self.device = flat, priors, b, device
        self.size, self.count = size, flat.image[0]
        if hasattr(flat, "lent"):
            self.maps, self.between, self.normal = flat.lent(self, size, device)
        else:
            self.maps, self.between = flat.room(size, device), flat.between.to(device)
            self.normal = flat.around(self.maps, self.between)
        self.phase = weight
        if real is not None:
            self.normal = _layout.real_around(self.normal, device)
        #: Stands for one array of the solver.
        self.like = b.new_empty(1, device=device).expand(size, *flat.image[1:])
        self._at = -1
        self._replay = replay(priors)
        self.lock = threading.Lock()  # one solve at a time has the maps

    def starts(self) -> list[int]:
        """The last part begins earlier and not all of it is new, so that one
        operator, with its plans, serves them all."""
        last = self.count - self.size
        return [*range(0, last, self.size), last]

    def _bring(self, x: torch.Tensor | None, at: int) -> torch.Tensor | None:
        if x is None:
            return None
        return self.of(x, at).contiguous().to(self.device)

    def _open(self, at: int) -> None:
        if at != self._at:
            self.flat.fill(self.maps, at, self.phase)
            for p in self.priors:
                if hasattr(p, "fill"):
                    p.fill(at, self.size, self.device)
            self._at = at

    def largest(self, value: Callable) -> float:
        """The largest of ``value(normal, b)`` over the parts."""
        found = 0.0
        for at in self.starts():
            self._open(at)
            found = max(found, value(self.normal, self._bring(self.b, at)))
        return found

    def at(self, at: int) -> LinearOperator:
        """The operator for the places from ``at`` on, until the next is asked for."""
        self._open(at)
        return self.normal

    def of(self, x: torch.Tensor, at: int) -> torch.Tensor:
        """The places of ``x`` from ``at`` on, as they lie there."""
        return x.permute(self.flat.order).narrow(0, at, self.size)

    def solve(self, run: Callable, x0=None, tol: float = 0.0, stack=None):
        """The image, from ``run(normal, b, priors, x0, tol)`` of every part.
        With a ``stack`` of images (and of ``x0``) in place of the one planned
        for, all of them: the maps of a part are brought once."""
        given = self.b[None] if stack is None else stack
        if isinstance(x0, list):  # nobody else holds it: read before it is written
            out = x0 = x0.pop().reshape(given.shape)
        else:
            if x0 is not None and stack is None:
                x0 = x0[None]
            how = {"memory_format": torch.contiguous_format}
            out = torch.empty_like(given, **how)
        sizes = [_items.size(whole, tol) for whole in given]
        for at in self.starts():
            self._open(at)
            for i, whole in enumerate(given):
                self._replay()
                b = self._bring(whole, at)
                limit = _items.limit(self, at, tol, sizes[i], b)
                start = None if x0 is None else self._bring(x0[i], at)
                x = run(self.normal, b, self.priors, start, limit)
                self.of(out[i], at).copy_(x)
        return out[0] if stack is None else out
