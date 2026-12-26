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

import copy
import math
import os
import threading
import types
from collections.abc import Callable, Sequence

import torch

from . import _cost, _items, _layout, _native, _stream
from ._apply import _leading
from ._call import extension
from ._denoiser import Denoiser
from ._linop import Gradient, LinearOperator

#: Applications from which one more pass over the maps is nothing.
ENOUGH = 4


def _asked() -> int | None:
    """``MRLANG_PLACES``: 0 never, 1 by the rule, more: so many at a time."""
    asked = os.environ.get("MRLANG_PLACES", "")
    return int(asked) if asked.isdigit() else None


def _many(asked: int | None) -> int:
    """So many at a time, if a number was asked for; else 0."""
    return asked if (asked or 0) > 1 else 0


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


def _apart(prior, rank: int) -> bool:
    """Whether a prior, moved, leaves the places along the first axis of an
    image of ``rank`` axes apart."""
    from . import priors

    if hasattr(prior, "fill"):  # voxel by voxel, for the places at hand
        return True
    if type(prior) is priors.ImplicitPrior:  # a network over flat images
        denoiser = prior.denoiser
        known = isinstance(denoiser, Denoiser) and not denoiser._forward_hooks
        return known and prior._transform is None and denoiser._stacks(rank)
    if type(prior) is priors.LocallyLowRank:
        # Without joint axes every other one is, those places among them.
        if prior.scaled or prior.joint_axes is None:
            return False
        return all(a % rank for a in (*prior.axes, *prior.joint_axes))
    if type(prior) is priors.LocallySparse:
        return all(a % rank for a in (*prior.axes, *prior.joint_axes))
    if type(prior) is priors.Average:
        known = priors.L1, priors.Wavelet, priors.LocallyLowRank, priors.LocallySparse
        return all(type(p) in known and _apart(p, rank) for p in prior.priors)
    axes = _axes(prior)
    return axes is not None and all(a % rank for a in axes)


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
) -> Places | _items.Items | None:
    """How to solve for a few places at a time on ``device``, with ``vectors``
    arrays like the image held by the solver; None to solve for all at once.
    ``terms``: what a linear solve has beside ``normal`` (``within``).  ``items``:
    or for a few frames, each with an operator of its own (``_items.py``)."""
    asked = _asked()
    if asked == 0 or applications < ENOUGH or b.dtype != torch.complex64:
        return None
    if not isinstance(normal, LinearOperator) or normal.ishape != tuple(b.shape):
        return None
    device = _stream._device(device)
    inner, real, weight = _layout.about_image(normal)
    flat = _layout._flat(inner) or _layout.several(inner)
    if flat is None and items:
        return _items.plan(normal, priors, b, device, applications, vectors, terms)
    # On a card a pass more on either side, or for the maps: not timed yet:
    # MRLANG_PLACES asks for it.
    around = real is not None or weight is not None
    around = around or type(flat) is _layout.Several
    if flat is None or (around and not asked and device.type != "cpu"):
        return None
    # Along another axis where the products are faster so and nothing looks across it.
    for flat in (_layout.places(inner, device), flat):
        found = flat and _along(flat, priors, terms, b)
        if found:
            break
    else:
        return None
    priors, terms = found
    card = device.type == "cuda"
    if getattr(flat, "always", False) and (asked or 0) < 2:
        size = min(flat.at_once, flat.image[0])
    else:
        # Nothing but this has the axes of a sum in an order that suits it: neither its
        # size nor the memory of the solver's vectors speaks for the volume as it is.
        only = type(flat) is _layout.Several
        size = extension().places_at_once(
            *(card, flat.image[0], tuple(flat.image[-2:]), flat.coils, flat.count),
            *(
                math.inf if only else float(vectors),
                applications,
                torch.get_num_threads(),
            ),
            *(_stream.budget(device) if card else 0, _many(asked)),
        )
        if only and not size:
            how = flat.image[-2:], flat.coils, flat.count, applications
            size = flat.image[0] * _cost.turned(flat.image[0], *how)
    if not size or (
        getattr(flat, "straight", False)
        and not _many(asked)
        and flat.held(size, vectors)
    ):
        return None
    few = Places(flat, priors, b, device, size, real, weight)
    few.held = vectors
    few.terms = [Gradient(few.like.shape, g.axes, g.scales) for g in terms]
    return few


def _along(flat, priors: Sequence, terms: Sequence[Gradient], b: torch.Tensor):
    """The priors and finite differences of a solve in the order of ``flat``; None
    where one of them looks from a place to the next."""
    priors = [_layout.moved(p, flat.order) for p in priors]
    priors = [_weighed(p, flat.image) for p in priors]
    if not all(p is not None and _apart(p, b.dim()) for p in priors):
        return None
    terms = [_turned(g, flat.order, b.shape) for g in terms]
    return None if any(0 in g.axes for g in terms) else (priors, terms)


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
    if few is None and _asked() != 0 and torch.device(device).type == "cpu":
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
                limit = _items.limit(self, tol, sizes[i], b)
                start = None if x0 is None else self._bring(x0[i], at)
                x = run(self.normal, b, self.priors, start, limit)
                self.of(out[i], at).copy_(x)
        return out[0] if stack is None else out
