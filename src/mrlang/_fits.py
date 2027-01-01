"""Fits of a signal model a few places at a time.  Where the encoding leaves the places
along an axis apart (a readout sampled in full), so does a model that works voxel by
voxel, and each place is a fit of its own: the images, what the encoding makes of them
and the model's derivative, one image for every contrast and unknown, are held for the
places at hand alone, as ``_places.py`` does for linear solves."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from . import _items, _layout, _places, _stream
from ._algebra import _Block
from ._call import extension
from ._linop import FFT, Diagonal, LinearOperator, Pad
from ._nlop import NonlinearOperator
from ._shape import Permute


class _Series(_layout.Flat):
    """Contrasts with a pattern each and the same coil maps.  The maps lie as those of
    one contrast do; the images as ``(contrasts, places, y, x)``."""

    def __init__(self, flats: list[_layout.Flat], shape) -> None:
        first = flats[0]
        between = torch.stack([f.between for f in flats])
        how = first.centred, first.corner
        super().__init__(
            *(first.coils, first.order, first.maps, first.pairs, between, how),
            first.shape,
        )
        self.count, self._shape = len(flats), tuple(shape)

    def around(self, maps: torch.Tensor, between: torch.Tensor) -> LinearOperator:
        """An image after the other, each by the kernel of a volume that a solve goes
        through a few places at a time (runtime/cuda/lines/plane.cuh): no line kernel
        has a pattern for every image beside maps that they share.  Small ones together
        on a processor."""
        points = self.coils * maps.shape[1] * math.prod(self.image[1:])
        if extension().series_apart(maps.device.type == "cuda", points):
            ones = [(1.0, super(_Series, self).around(maps, w)) for w in between]
            return _Block(ones, 0, 0, inew=True, onew=True)
        image = (self.count, maps.shape[1], *self.image[1:])
        full = (self.coils, *image)
        wide = (*full[:-2], *between.shape[-2:])
        D = _layout._Placed(maps[:, None], image, self.pairs, (1,))
        flat = FFT(wide, axes=(-2, -1), centred=self.centred)
        A = flat @ D
        if self.corner is not None:
            A = flat @ Pad(full, wide, corner=self.corner) @ D
        return A.H @ Diagonal(between[:, None], wide) @ A


def _series(normal: LinearOperator) -> _Series | None:
    """``normal`` where each contrast is a volume with places apart."""
    shape = normal.ishape
    if len(shape) != 4:
        return None
    found = _items.separate(normal)
    if found is None or found.axes != (0,):
        return None
    flats = [_layout._flat(found.one(t, 0)) for t in range(shape[0])]
    if any(f is None or f.kernels is not None or f.lead for f in flats):
        return None
    kinds = {
        (f.order, f.maps.data_ptr(), f.maps.shape, f.maps.stride(), f.pairs)
        + (f.between.shape, f.between.dtype, f.centred, f.corner)
        for f in flats
    }
    return _Series(flats, shape) if len(kinds) == 1 else None


class _Ordered(NonlinearOperator):
    """A model whose images, of ``shape``, have their axes in another order."""

    def __init__(self, model: NonlinearOperator, shape, order: tuple[int, ...]) -> None:
        self.model, self.ishape = model, model.ishape
        self.turn = Permute(shape, order)
        self.oshape = self.turn.oshape

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self.turn(self.model._evaluate(x))

    def _relinearize(self, x, J):
        y, J = self.model._relinearize(x, None)
        return self.turn(y), self.turn @ J

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        y, J = self.model._approximate(x, None)
        return self.turn(y), self.turn @ J


class Fits:
    """The fits of all places of ``problem``, a ``_model._Problem``.  The images of a
    part have their axes in the ``order`` of ``parts``' operator, the places along
    ``axis`` of the image; ``model`` is as it was when the fit began."""

    def __init__(self, problem, model, parts, order, axis, held, prior=None) -> None:
        self.model = model
        self.problem, self.parts, self.order = problem, parts, order
        self.axis, self.held, self.prior = axis, held, prior

    def solve(self, run, x0: torch.Tensor, centre: torch.Tensor | None):
        """The unknowns, from ``run(problem, x0, centre, share, prior)`` of every
        part; ``share`` is that of all places."""
        parts, problem, size = self.parts, self.problem, self.parts.size
        out = torch.empty_like(x0, memory_format=torch.contiguous_format)

        def few(v, at, ahead=self.model._ahead):
            return None if v is None else v.narrow(ahead + self.axis, at, size)

        b = problem.b
        like = b[:1].narrow(1 + self.axis, 0, 1).expand(len(b), *b.shape[1:])
        like = few(like, 0, 1)
        again = _places.replay([] if self.prior is None else [self.prior])
        with _stream.reserve(like, self.held):

            def step(at, owned, index):
                again()
                model, images = self.model._voxels(self.axis, at, size), few(b, at, 1)
                if self.order != tuple(range(b.dim())):
                    model = _Ordered(model, images.shape, self.order)
                encoding = SimpleNamespace(N=parts.at(at))
                images = images.permute(self.order).contiguous()
                part = problem.part(model, encoding, images)
                x = run(
                    part, few(x0, at), few(centre, at), size / parts.count, self.prior
                )
                few(out, at).copy_(x)

            _items.visit(parts, step)
        return out


def _apart(prior, shape, axis: int):
    """``prior`` for a few places along ``axis`` of the unknowns; None where it looks
    from one to the next, or nobody knows."""
    seen, whole = _layout.looks(prior, len(shape))
    return None if whole or seen >> axis & 1 else _places._weighed(prior, shape)


def plan(problem, x0: torch.Tensor, products: int, prior=None) -> Fits | None:
    """How to fit a few places at a time where that pays, for so many ``products`` with
    the derivative.  ``prior``: of the unknowns."""
    asked = _places._asked()
    if problem.E is None or problem.framed is not None:
        return None
    if not extension().may_part(products, asked):
        return None
    b, normal = problem.b, problem.E.N
    if x0.dtype.to_complex() != torch.complex64 or b.dtype != torch.complex64:
        return None
    if {x0.dim(), b.dim()} != {4}:
        return None
    inner, real, weight = _layout.about_image(normal)
    if real is not None:
        return None
    flat = _layout._flat(inner)
    if flat is None:
        flat = _series(inner)
    if flat is None:
        return None
    model = problem.inner._read_for(x0)
    if model._voxels(0, 0, 1) is None:
        return None
    # The axes of the volume in the order of the planes, the places the first.
    volume = [a - flat.lead for a in flat.order if a >= flat.lead]
    if prior is not None:
        prior = _apart(prior, x0.shape, model._ahead + volume[0])
        if prior is None:
            return None
    card = b.device.type == "cuda"
    # Beside the data the images twice, their derivative, and seven of the unknowns.
    maps = x0.numel() / b[0].numel()
    held = 3 + maps + 7 * maps * x0.element_size() / b.element_size() / len(b)
    budget = _stream.budget(b.device) if card else 0
    folds = card and _layout.folded(normal, b.device)
    size = extension().fits(
        flat.said(weight is not None, folds),
        (card, torch.get_num_threads(), products, held, budget),
        *(asked, _layout._asked(_layout.ORDERED)),
    )
    if not size:
        return None
    series = type(flat) is _Series
    order = (0, *(1 + a for a in volume)) if series else tuple(flat.order)
    parts = _places.Places(flat, [], b, b.device, size, None, weight)
    return Fits(problem, model, parts, order, volume[0], held, prior)
