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

from collections.abc import Callable, Sequence

import torch

from . import _cost, _lattice, _runtime, _stream
from ._field import Strained
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    Gradient,
    LinearOperator,
    Mix,
    Multiply,
    Scattered,
    _Adjoint,
    adjoint_pair,
)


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
        return x.permute(*range(lead), *(lead + a for a in order)).contiguous()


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
    if device.type != "cpu" or b.device.type != "cpu" or b.dtype != torch.complex64:
        return None  # a card's kernels take flat images one launch each: not yet
    if not isinstance(normal, LinearOperator) or normal.ishape != tuple(b.shape):
        return None
    if _lattice.stand_in(normal, device) is not normal:
        return None  # short transforms: the maps are read as they lie
    found = _flat(normal)
    if found is None:
        return None
    order, (coils, count), make = found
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
    made = make(scattered)
    if made is None or not _runtime.line_kernel(made, device):
        return None
    return Order(order, made), priors


def _same(weights: torch.Tensor, axis: int) -> bool:
    """Whether weights given in full are alike all along ``axis``."""
    first = weights.narrow(axis, 0, 1)
    if not torch.equal(weights.narrow(axis, weights.shape[axis] - 1, 1), first):
        return False
    return bool((weights == first).all())


def _flat(normal: LinearOperator):
    """The normal operator ``C.H F.H K F C`` of a volume where ``K``, a
    pattern or a matrix across coefficients, is alike along one transformed
    axis: the order with that axis in front, the coils and coefficients, and
    what makes the operator."""
    factors = normal._factors()
    if len(factors) < 5:
        return None
    C, F = factors[-1], factors[-2]
    if type(C) is not Coils or type(F) is not FFT or F._forward is not None:
        return None
    if getattr(C, "_live", None) is not None:
        return None
    if not (adjoint_pair(factors[0], C) and adjoint_pair(factors[1], F)):
        return None
    rank = len(C.ishape)
    lead = rank - 3
    # coils, maybe coefficients, and a volume transformed along its three axes
    if lead not in (0, 1) or F.axes != tuple(range(lead + 1, lead + 4)):
        return None
    between = factors[2:-2]
    if any(getattr(f, "_live", None) is not None for f in between):
        return None
    shape = F.oshape
    volume = shape[-3:]

    def middle(axis: int):
        """The weights over the volume, with ``axis`` of it left out; None
        where they are not alike along it."""
        weights = []
        for f in between:
            g = f.op if isinstance(f, _Adjoint) else f
            matrix = type(g) is Mix
            if matrix and not (g.packed and g.places is None and g.axis == 1 == lead):
                return None
            if not matrix and (not isinstance(g, Multiply) or g.ishape != g.oshape):
                return None
            if getattr(g, "pairs", False):
                return None
            w, before = g.weights, int(matrix)
            space = tuple(w.shape[before:])
            if len(space) > 3:
                return None  # one for each image
            # An axis given with size one, or in front and not at all.
            space = (1,) * (3 - len(space)) + space
            w = w.reshape(*w.shape[:before], *space)
            known = space[axis] == 1 != volume[axis]
            known = known or (not matrix and len(shape) - 3 + axis in g._constant)
            if not known and not _same(w, before + axis):
                return None
            w = w.expand(*w.shape[:before], *volume)
            weights.append(
                (matrix, w.select(before + axis, 0), isinstance(f, _Adjoint))
            )
        return weights

    # The last axis first: a readout.
    for axis in (2, 1, 0):
        weights = middle(axis)
        if weights is not None:
            break
    else:
        return None
    if lead and [m for m, *_ in weights] != [True]:
        return None
    kept = [a for a in range(3) if a != axis]
    order = (lead + axis, *range(lead), *(lead + a for a in kept))

    def make(scattered: bool = False):
        image = tuple(C.ishape[a] for a in order)
        full = (C.oshape[0], *image)
        maps = C.weights  # (coils, [1 or coefficients,] z, y, x)[, 2 for pairs]
        if lead and maps.shape[1] != 1:
            return None
        axes = (0, *(1 + a for a in order), *([rank + 1] if C.pairs else []))
        maps = maps.permute(axes)
        flat = FFT(full, axes=(-2, -1), centred=F.centered)
        D = _Placed(maps if scattered else maps.contiguous(), image, C.pairs)
        if lead:
            K = Mix(weights[0][1], full, axis=2, packed=True)
        else:
            w = None
            for _, each, adjoint in weights:
                each = each.float() if each.dtype == torch.bfloat16 else each
                each = each.conj() if adjoint else each
                w = each if w is None else w * each
            if w.is_complex():
                if bool((w.imag != 0).any()):
                    return None
                w = w.real
            K = Diagonal(w.contiguous(), full)
        made = D.H @ flat.H @ K @ flat @ D
        made._in_lines = True  # only these kernels join the solver's passes
        return made

    return order, (C.oshape[0], C.ishape[0] if lead else 1), make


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
        self._scattered = None if maps.is_contiguous() else Scattered(maps)

    def _argument(self):
        return self._scattered or self.weights
