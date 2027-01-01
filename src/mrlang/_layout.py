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
and names no kind of scan; the cost model says whether it pays
(runtime/common/arrange.h).

Anderson, Tamir et al., arXiv 1809.04195, section IV, solve one place along the
readout after the other for the same reason.
"""

from __future__ import annotations

import copy
import ctypes
import functools
import math
import os
import threading
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import torch

from . import _apply, _choices, _coils, _cost, _counts, _lattice, _runtime, _stream
from ._autograd import live
from ._call import extension
from ._field import Strained
from ._infimal import Pair
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    Gradient,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    RealPart,
    Scattered,
    _Adjoint,
    _product,
    _real_parts,
    adjoint_pair,
    as_given,
    refilled,
    weighed,
)
from ._rewrite import _plain, planes
from ._rounding import halves
from ._shape import Permute, Reshape


class Order:
    """The image's axes in another order, and the normal operator on it."""

    def __init__(self, order: Sequence[int], normal, lend: Lending | None = None):
        self.order, self.normal, self.lend = tuple(order), normal, lend
        self._back = tuple(sorted(range(len(self.order)), key=self.order.__getitem__))

    def there(self, x: torch.Tensor | None) -> torch.Tensor | None:
        """``x``, whose last axes are those of the image, in the new order."""
        if x is None:
            return None
        lent = self.lend and self.lend.image(x, self.order)
        return self._turn(x, self.order) if lent is None else lent

    def back(self, x: torch.Tensor) -> torch.Tensor:
        """An array of the solve as the caller has them."""
        return self._turn(x, self._back)

    def back_split(self, v: torch.Tensor, G, there) -> torch.Tensor:
        """A split of ADMM, ``G x`` for the caller's transform and ``there`` for
        the same one here: finite differences lie in the order of their axes."""
        if G is None:
            return self.back(v)
        if type(G) is Strained:
            at = G.order(there, self.order)
        else:
            at = [there.axes.index(self.order.index(a)) for a in G.axes]
        # In the memory of ``v``, which nobody else reads: an image at a time.
        v = v.contiguous()
        out = v.view(len(at), *(v.shape[1:][a] for a in self._back))
        left = set(range(len(at)))
        while left:
            first = to = min(left)
            held = self._turn(v[to], self._back, copy=True)
            while True:
                left.remove(to)
                if at[to] == first:
                    out[to] = held
                    break
                out[to] = self._turn(v[at[to]], self._back)
                to = at[to]
        return out

    def watch(self, monitor: Callable | None) -> Callable | None:
        """``monitor`` as the solver calls it."""
        return monitor and (lambda i, x: monitor(i, self.back(x)))

    @staticmethod
    def _turn(x: torch.Tensor, order: Sequence[int], copy=False) -> torch.Tensor:
        lead = x.dim() - len(order)
        turned = x.permute(*range(lead), *(lead + a for a in order))
        out = contiguous(turned)
        return out.clone() if copy and out.data_ptr() == x.data_ptr() else out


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


class Lent:
    """Arrays of three axes, one behind the other in ``x`` on a card, turned where they
    lie into ``order``: ``t`` is ``x`` meanwhile.  The memory of one is needed to turn
    them, and none after."""

    def __init__(self, turn: Callable, x: torch.Tensor, order, stream) -> None:
        self.turn, self.x, self.stream = turn, x, stream
        pair = x.dim() == 5  # both parts of a number, in half precision
        items, *image = x.shape[:4]
        shape = [image[a] for a in order]
        here = [math.prod(image[a + 1 :]) for a in order]
        there = [math.prod(shape[k + 1 :]) for k in range(3)]
        table = ctypes.c_int64 * 4
        self.how = table(1, *here), table(1, *there), table(1, *shape)
        self.size = x.element_size() * (2 if pair else 1)
        self.t = x.view(items, *shape, *([2] if pair else []))
        self.turned = ctypes.c_int(0)  # written by ``turn`` itself

    def go(self, back: bool) -> None:
        one = self.x[0]
        try:
            spare = torch.empty_like(one)
        except torch.OutOfMemoryError:
            if not back:
                return
            # The caller's arrays come back whatever happened: by way of the host.
            spare = torch.empty(one.shape, dtype=one.dtype, pin_memory=True)
        given = self.x.data_ptr(), len(self.x), *self.how, self.size, int(back)
        self.turn(*given, spare.data_ptr(), ctypes.byref(self.turned), self.stream)
        if back and not spare.is_cuda:
            torch.cuda.synchronize(one.device)


class Lending:
    """Lends a solve the coil maps and the data it was given: they are turned into the
    order of its kernels where they lie, and back at its end, to the bit.  A second copy
    of the maps is up to four times the memory of the whole solve.

    Nobody may look at them meanwhile.  So only where no ``monitor`` is called, the
    ``priors`` are those of the library, no other thread of the program runs that it
    would wait for, and the card is idle before and after (``mr.memory(lend=False)``
    for a program that knows of someone else)."""

    def __init__(self, priors=(), data=(), monitor: Callable | None = None) -> None:
        self.data = [t.detach() for t in data if t is not None]
        self.priors, self.monitor = priors, monitor
        self.lent: list[Lent] = []

    def __enter__(self) -> Lending:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """What was lent, as it was."""
        if not self.lent:
            return
        device = self.lent[0].x.device
        torch.cuda.synchronize(device)
        while self.lent:
            if self.lent[-1].turned.value:
                self.lent[-1].go(back=True)
            self.lent.pop()
        torch.cuda.synchronize(device)

    def _allowed(self, maps: torch.Tensor) -> bool:
        from ._solvers import _library_prior

        if self.lent or self.monitor is not None or not _stream.lends():
            return False
        if not _whole(maps) or any(_overlap(maps, t) for t in self.data):
            return False
        if not all(map(_library_prior, self.priors)):
            return False
        me = threading.current_thread()
        return not any(
            t is not me and not t.daemon and not t.name.startswith("mrlang")
            for t in threading.enumerate()
        )

    def maps(self, maps: torch.Tensor, order) -> torch.Tensor | None:
        """Coil maps ``(coils, z, y, x)`` in ``order``, or None: not to be lent."""
        lib = _runtime.solver_library("cuda")
        if lib is None or not self._allowed(maps):
            return None
        torch.cuda.synchronize(maps.device)
        return self._lend(lib.mrlang_cuda_turned_within, maps, order)

    def _lend(self, turn, x, order) -> torch.Tensor | None:
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device).cuda_stream
            lent = Lent(turn, x, order, stream)
            self.lent.append(lent)  # before anything is turned
            lent.go(back=False)
        if lent.turned.value:
            return lent.t
        self.lent.pop()
        return None

    def volume(self, x: torch.Tensor, order) -> torch.Tensor | None:
        """What belongs to the encoding beside its maps, such as the phase of the image,
        in ``order``; None: not to be lent."""
        others = [one.x for one in self.lent] + self.data
        if not self.lent or not _whole(x) or any(_overlap(x, t) for t in others):
            return None
        turn = _runtime.solver_library("cuda").mrlang_cuda_turned_within
        made = self._lend(turn, x[None], order)
        return None if made is None else made[0]

    def image(self, x: torch.Tensor, order) -> torch.Tensor | None:
        """An image of the solve in ``order``; None where it has to be copied."""
        x = x.detach()
        for one in self.lent:
            if one.x.data_ptr() == x.data_ptr() and one.x[0].shape == x.shape:
                return one.t[0]
        if not self.lent or not any(_same_place(x, t) for t in self.data):
            return None
        if any(_overlap(x, t) and not _same_place(x, t) for t in self.data):
            return None
        if not _whole(x):
            return None
        turn = _runtime.solver_library("cuda").mrlang_cuda_turned_within
        made = self._lend(turn, x[None], order)
        return None if made is None else made[0]


def _whole(x: torch.Tensor) -> bool:
    return x.is_cuda and x.is_contiguous() and not (x.is_conj() or x.is_neg())


def _ends(x: torch.Tensor) -> tuple[int, int]:
    one = x.element_size()
    far = sum((n - 1) * s for n, s in zip(x.shape, x.stride(), strict=True))
    return x.data_ptr(), x.data_ptr() + (far + 1) * one


def _overlap(x: torch.Tensor, y: torch.Tensor) -> bool:
    (a, b), (c, d) = _ends(x), _ends(y)
    return x.device == y.device and a < d and c < b


def _same_place(x: torch.Tensor, y: torch.Tensor) -> bool:
    return x.data_ptr() == y.data_ptr() and x.shape == y.shape


def moved(prior, order: Sequence[int]):
    """``prior`` on an image whose axes are in ``order``; None where it does
    not say how."""
    make = getattr(prior, "moved", None)
    return None if make is None else make(tuple(order))


#: Whether a solve has its axes in the order of the product's kernels; None: as
#: runtime/common/arrange.h says.
ORDERED: bool | None = None

#: `Maps` of arrange.h.
COPIED, LENT = 1, 2

#: Every axis, for what may look anywhere.
EVERY = (1 << 32) - 1


def _asked(value: bool | None) -> int:
    return -1 if value is None else int(value)


def _bits(axes: Sequence[int], rank: int) -> int:
    return sum(1 << a for a in {a % rank for a in axes})


def looks(prior, rank: int) -> tuple[int, bool]:
    """What runtime/common/arrange.h asks about a prior on images of ``rank`` axes: as
    bits, those along which it looks from one voxel to another; and whether it has
    arrays for the whole image."""
    from . import priors  # made on top of the solvers
    from ._denoiser import Denoiser

    kind = type(prior)
    if hasattr(prior, "fill"):  # voxel by voxel, for the places at hand
        return 0, False
    if kind is priors.ImplicitPrior:  # a network over flat images
        net = prior.denoiser
        known = isinstance(net, Denoiser) and not net._forward_hooks
        if not known or prior._transform is not None:
            return EVERY, False
        return _bits(net._looks(rank), rank), False
    if kind is priors.Average:
        known = priors.L1, priors.Wavelet, priors.LocallyLowRank, priors.LocallySparse
        if any(type(p) not in known for p in prior.priors):
            return EVERY, False
        each = [looks(p, rank) for p in prior.priors]
        return (
            functools.reduce(int.__or__, (e[0] for e in each)),
            any(e[1] for e in each),
        )
    axes = *(getattr(prior, "axes", None) or ()), *(
        getattr(prior, "joint_axes", None) or ()
    )
    if kind is priors.LocallyLowRank:
        # Without joint axes every other one is.  A weight by the number of blocks is
        # that of the whole image (`_places._weighed`), if it is a number.
        whole = prior.scaled and torch.is_tensor(prior.weight)
        return EVERY if prior.joint_axes is None else _bits(axes, rank), whole
    known = (
        priors.L1,
        priors.L2,
        priors.NonNegative,
        priors.Wavelet,
        priors.TotalVariation,
        priors.TotalGeneralizedVariation,
        priors.LocallySparse,
    )
    if kind in known:
        arrays = kind is not priors.LocallySparse and any(
            torch.is_tensor(v) and v.numel() != 1 for v in vars(prior).values()
        )
        return _bits(axes, rank), arrays
    return EVERY, False


def solved(laid, run: Callable, *images, monitor=None) -> torch.Tensor:
    """The image from ``run(normal, priors, *images)`` in the order of ``laid``
    (``plan``); with a ``monitor``, that comes last."""
    order, priors = laid
    there = [order.there(x) for x in images]
    if monitor is not None:
        there.append(order.watch(monitor))
    return order.back(run(order.normal, priors, *there))


def plan(
    normal,
    priors,
    b: torch.Tensor,
    device,
    applications: int,
    lend: Lending | None = None,
):
    """The order for a solve that applies ``normal`` so many times to images
    like ``b``, with the priors for it: ``(Order, priors)``, or None to leave
    everything where it is.  ``lend``: where the maps and the data may
    be turned where they lie."""
    device = b.device if device is None else torch.device(device)
    if device != b.device or b.dtype != torch.complex64:
        return None
    if device.type == "cuda":
        return _on_card(normal, priors, b, applications, lend)
    if device.type != "cpu":
        return None
    if not isinstance(normal, LinearOperator) or normal.ishape != tuple(b.shape):
        return None
    if b.ndim < 3:  # Both Flat and a sum of Flats need a volume.
        return None
    inner, real, weight = about_image(normal)
    if any(_lattice.stand_in(op, device) is not op for op in (normal, inner)):
        return None  # short transforms: the maps are read as they lie
    found = _flat(inner)
    if found is not None and found.kernels is not None:
        return None  # made for a few places at a time (_places.py)
    found = found or several(inner)
    if found is None or found.corner is not None:
        return None
    order = found.order
    shape = [b.shape[a] for a in order]
    solve = False, torch.get_num_threads(), applications, 0.0, _stream.budget(device)
    said = found.said(weight is not None)
    if not extension().ordered(said, solve, _asked(ORDERED)):
        return None
    priors = [moved(p, order) for p in priors]
    if any(p is None for p in priors):
        return None
    for p in priors:  # finite differences and what works on the image itself
        G = p.transform(tuple(shape))
        if G is not None and type(G) not in (Gradient, Strained, Pair):
            return None
    made = _laid(normal, found, real, weight, device)
    if made is None:
        return None
    laid = Order(order, None)
    laid.normal = made
    return laid, priors


def _laid(normal, found, real, weight, device) -> LinearOperator | None:
    """The operator that ``plan`` puts in the place of ``normal`` on a processor, or
    None where no kernel takes it.  Kept with ``normal`` until a weight is written into:
    what is planned for it stays with it, and planning takes as long as several
    iterations on a small volume."""
    # Not with a large phase, of which it has a copy.
    small = weight is None or weight.numel() * weight.element_size() <= SMALL
    plain = type(found) is Flat and small
    seen = _written(normal._factors()) if plain else None
    key = "laid", device
    kept = None if seen is None else normal._kept.get(key)
    if kept is not None and kept[0] == seen:
        return kept[1]
    made = found.lies(weight)
    one = made.terms[0][1] if type(found) is Several else made
    if not _runtime.line_kernel(weighted(one)[0], device):
        made = None
    elif real is not None:
        made = real_around(made, device)
    if seen is not None:
        normal._kept[key] = seen, made
    return made


def _on_card(normal, priors, b: torch.Tensor, applications: int, lend=None):
    """``plan`` on a card: its kernel keeps a plane in the card's cache where the
    planes lie one behind the other (runtime/cuda/lines/plane.cuh).  In the caller's
    order every product turns the maps, a few places at a time (columns.cuh).  So a
    solve turns them once: where they lie, if nobody looks (``Lending``); or into a
    copy, which is up to four times the memory and has to be asked for
    (``mr.memory(copies=True)``).  Real images have the constraint around the kernel, as
    on a processor, and a phase of theirs is turned as the maps are."""
    # 0: never, 1: with a copy, 2: lent
    asked, copies = int(os.environ.get("MRLANG_TURNED", -1)), _stream.copies()
    if not isinstance(normal, LinearOperator):
        return None
    if asked == 0 or (asked < 0 and not copies and lend is None):
        return None
    whole, (normal, real) = normal, _constrained(normal)
    if "_around" in whole.__dict__:
        return None  # it is turned already
    phase = None if real is None else real.scale
    if normal.ishape != tuple(b.shape) or folded(normal, b.device):
        return None
    found = _flat(normal)
    if found is None or found.lead or found.kernels is not None or found.order[0] == 0:
        return None
    if found.corner is not None or found.maps.device != b.device:
        return None
    if phase is not None:
        apart = getattr(real, "_live", None) is None and phase.device == b.device
        if not apart or phase.numel() != b.numel():
            return None
        phase = phase.view(normal.ishape[-3:])
    if all(_runtime.transforms(n) for n in b.shape[1:]) and _flat(normal, (0,)):
        return None  # the planes that lie one behind the other already will do
    if not all(_runtime.transforms(n) for n in found.image[1:]):
        return None
    priors = [moved(p, found.order) for p in priors]
    if any(p is None for p in priors):
        return None
    for p in priors:
        G = p.transform(found.image)
        if G is not None and type(G) not in (Gradient, Strained, Pair):
            return None
    if places(normal, b.device) is not None:
        return None  # one pass over the image in its own order, as in `one_axis`
    copy = found.maps.numel() * found.maps.element_size()
    spare = _stream.spare(b.device)
    maps = extension().turned_on_card(
        *(applications, copy, b.numel(), spare, copies, lend is not None, asked)
    )
    if maps == COPIED:
        made, lend = found.normal(), None
        phase = None if phase is None else phase.permute(found.order).contiguous()
    elif maps == LENT:
        kernels = found.around(torch.empty_like(found.maps[:, :1]), found.between)
        if not _runtime.line_kernel(kernels, b.device):
            return None  # before anything is turned
        C = normal._factors()[-1]
        maps = lend.maps(C.weights, found.order)
        if maps is None:
            return None
        made = found.lying(maps)
        made._in_lines = True
        if phase is not None and (phase := lend.volume(phase, found.order)) is None:
            lend.close()
            return None
    else:
        return None
    if not _runtime.line_kernel(made, b.device):
        if lend is not None:
            lend.close()
        return None
    made._whole = True  # what it holds is a few planes
    if real is not None:
        made = real_around(made, b.device, phase)
        made._whole = True
    return Order(found.order, made, lend), priors


def folded(normal, device) -> bool:
    """Whether a regular pattern takes short transforms: its maps are read as they lie,
    where an order of its own, or a few places at a time, would do whole ones."""
    short = _lattice.stand_in(normal, device)
    kinds = [type(_lattice._plainly(f)) for f in short._factors()]
    return short is not normal and _lattice.Fold in kinds


def _constrained(normal: LinearOperator):
    """What is inside a constraint to real images (``mr.RealImage``), and its
    ``RealPart``; ``normal`` itself and None where there is none."""
    known = normal.__dict__.get("_around") or normal._kept.get("constrained")
    if known is not None:
        return known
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
    known = "_apart" in inner[0].__dict__
    known = known or any(hasattr(inner[0], n) for n in ("on_pairs", "terms"))
    alone = len(inner) < 2 and not known
    if alone or inner[-1].ishape != normal.ishape:
        return normal, None
    # Kept, with what every solve would find out about it again.
    made = normal._kept["constrained"] = _product(inner), real
    return made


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


def real_around(made, device, phase=None) -> LinearOperator:
    """``made`` on real images, or on those of a ``phase`` over all their axes.
    Dropping the imaginary part is a pass on either side, not a part of the kernel."""
    shape = made.ishape
    made = _lattice.stand_in(made, device)
    if phase is None:
        R = RealPart(shape, shape[0])
        whole = _in_steps(R, made, R, device=device)
    else:  # a scale is over the axes after the first
        R, one = RealPart((1, *shape), 1, phase), Reshape((1, *shape), shape)
        whole = _in_steps(one.H, R.H, one, made, one.H, R, one, device=device)
    # With what it says of its kernels, which factors do not.
    whole._around = made, R
    return whole


def _in_steps(*parts, device) -> LinearOperator:
    """The product of ``parts``, one after the other: the last runs first."""
    whole = parts[0]
    for part in parts[1:]:
        whole = whole @ part
    # These are its steps: no trial of others, which a solve that makes its operator
    # anew would do each time.
    whole._no_passes = True
    steps = [_apply._plan(op, device).steps for op in parts[::-1]]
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
    made = _in_steps(left, short, right, device=device)
    made._short_why = getattr(short, "_short_why", None)
    return made


def one_way(op: LinearOperator, device) -> LinearOperator | None:
    """``shortened`` for an encoding of real images, or its adjoint, alone."""
    factors = op._factors()

    def ends(some: list) -> int:
        """How many of the first of ``some`` are the constraint."""
        at = 1 if type(some[0]) is Reshape else 0
        real = getattr(some[at], "op", some[at]) if at < len(some) else None
        if type(real) is not RealPart or real.count != real.ishape[0]:
            return 0
        at += 1
        return at + (at < len(some) and type(some[at]) is Reshape)

    left, right = ends(factors), ends(factors[::-1])
    if bool(left) == bool(right) or left + right >= len(factors):
        return None
    cut = left or len(factors) - right
    parts = [_product(factors[:cut]), _product(factors[cut:])]
    inner = parts[1 if left else 0]
    short = _lattice.stand_in(inner, device)
    if short is inner:
        return None
    parts[1 if left else 0] = short
    made = _in_steps(*parts, device=device)
    made._short_why = getattr(short, "_short_why", None)
    return made


class _Lines(Diagonal):
    """Weights of a volume's frequencies that are one along the readout."""

    _shared = (2,)


class _LineMix(Mix):
    """A packed matrix across the coefficients of ``(coils, coefficients, z, y,
    x)``, one for every ``x``: ``weights`` is ``(entries, z, y, 1)``.  Or with the
    coefficients ``behind`` z, one for every z as well: ``(entries, y, 1)``, as in
    two dimensions."""

    def __init__(self, weights: torch.Tensor, shape, behind: bool = False) -> None:
        self.ishape = self.oshape = tuple(shape)
        self.behind = behind
        self.axis, self.packed, self.places, self.runs = 1 + behind, True, None, False
        self.weights = weights
        self._keep_live(weights)

    def _emit(self, e) -> str:
        elem = "complex<f32>" if self.weights.is_complex() else "f32"
        w = f"tensor<{'?x' * (self.weights.dim() - 1)}1x{elem}>"
        return e.emit(
            f"mri.mix {e.weight(self.weights, w)} {{axis = {self.axis}, packed = true}} : {w} as {self.type}"  # noqa: E501
        )


def columns(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator whose pattern is alike along the readout, without its
    transform there (runtime/cuda/lines/columns.cuh): a processor's kernel then
    takes a few places of the readout through all coils, and no coil's image is an
    array; a card's holds one coil's volume, of every coefficient of a temporal
    basis.  None where it is not one, or that kernel is missing.  Maps kept as
    k-space kernels are made in a processor's kernel, a piece at a time, and with a
    basis in a card's, for all coils of a few places (strips.cuh); without one a card
    has them made for the coils of a slab, beside it.  Whole transforms are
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
    if card and not lead:  # alike along the first axis as well: planes as they lie
        flat = outermost(normal, device)
        if flat is not None and flat._whole:  # 40 x 256 x 256, A40: 1.8 ms for 6.1
            return flat
    if card and not all(_runtime.transforms(n) for n in C.ishape[lead : lead + 2]):
        return None
    if card and lead and C.ishape[0] > 1:
        if not _runtime.series_fits(C.ishape[lead + 1], C.ishape[0], volume=True):
            return None  # 640 places of 8 coefficients are more than a block holds
    w = torch.fft.ifftshift(w, dim=(-2, -1)) if found.centred else w
    w = w[..., None].contiguous()
    F = FFT(C.oshape, axes=(lead + 1, lead + 2), centred=False)
    if lead:
        K = _LineMix(w.float() if w.dtype == torch.bfloat16 else w, C.oshape)
    else:
        K = _Lines(w, C.oshape)
    kept = found.kernels is not None
    if kept and (not card or _strung(C, lead)):
        M = _coils.Made(C)
        made = M.H @ F.H @ K @ F @ M
        if C.scale is not None:
            S = Diagonal(C.scale, C.ishape)
            made = S @ made @ S
        if _runtime.line_kernel(made, device):
            made._in_lines = made._whole = True  # no coil's volume: no slabs
            return made
        if not card:
            return None
    made = C.H @ F.H @ K @ F @ C
    if not _runtime.line_kernel(made, device):
        return None
    made._in_lines, made._whole = True, not kept
    return made


def _strung(C, lead: int) -> bool:
    """Whether a card's kernel makes the maps itself, for all coils of a few places."""
    kernel = C.kernels.shape[-3:]
    if not lead or C.oshape[0] < 2 or any(map(int.__lt__, C.spatial, kernel)):
        return False
    return _runtime.strung_fits(C.spatial[0], C.ishape[0], kernel[0])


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
    if not halves() or device.type != "cuda" or not isinstance(normal, LinearOperator):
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
    # For lengths they do not take, and a few small images, another kernel is faster.
    made._in_lines = False
    made._whole = _choices.taken(made)  # what it holds is a few planes
    return made


#: How much less a longer grid has to take by the formula to be made, and how much more
#: it may where its slices stay in the card's cache (counts.h, ``plane``): it works in
#: a third to two fifths less then, and keeps 4 to 16 MiB more for the function.  A40,
#: 8 coils, told and measured part of the time inside cuFFT: in the cache
#: 40 x 262 x 256 1.04 and 0.82 (26 MiB for 44), 40 x 164 x 164 1.02 and 0.58,
#: 40 x 298 x 256 0.95 and 0.72; not in it 40 x 410 x 400 1.00 and 1.24,
#: 160 x 164 x 160 1.06 and 1.04, 64 x 262 x 256 1.11 and 1.01.
LONGER = 0.9
IN_CACHE = 1.05


def longer(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator with a length that no line kernel of the card transforms, such
    as 164 = 4 x 41 or 255 = 15 x 17, as a convolution on a grid zero-filled along that
    axis to at least ``2 n - 1`` places: the same circulant, by line kernels.  None
    where it is not one, or the library's transform is predicted to take no longer.
    A40, ms, 8 coils: 160 x 160 x 164 8.2 for 10.2, 40 x 255 x 255 4.3 for 6.3; but
    164 x 160 x 160 11.8 for 10.2, 164^3 22 for 15 (bench/odd_lengths.py)."""
    if device.type != "cuda" or _runtime.lines() is None:
        return None
    factors = normal._factors()
    if len(factors) not in (5, 6) or _choices.taken(normal):
        return None
    C, (F, back), inner = factors[-1], _plain(factors[-2]), factors[2:-2]
    if type(C) not in (Coils, _Placed) or type(F) is not FFT or back:
        return None
    if not adjoint_pair(factors[0], C) or not adjoint_pair(factors[1], factors[-2]):
        return None
    inner = [_plain(f)[0] for f in inner]
    if not all(isinstance(f, Multiply) and f.ishape == f.oshape for f in inner):
        return None
    if any(f.pairs or getattr(f, "_rewritten", False) for f in inner):
        return None
    if any(getattr(f, "_live", None) is not None for f in (C, *inner)):
        return None
    shape, d = F.oshape, len(F.axes)
    if tuple(F.axes) != tuple(range(len(shape) - d, len(shape))):
        return None
    small = shape[-d:]
    long = [
        n if _runtime.transforms(n) else _runtime.line_length(2 * n - 1) for n in small
    ]
    if not all(long):
        return None
    wide = (*shape[:-d], *long)

    def filled(K):
        P = Pad(shape, wide, corner=True)
        G = FFT(wide, axes=F.axes, centred=False)
        return _product([factors[0], P.H, G.H, Diagonal(K, wide), G, P, C])

    w = math.prod(map(as_given, inner[1:]), start=as_given(inner[0]))
    if w.is_complex() or any(n != 1 for n in w.shape[:-d]):
        return None  # a pattern for each frame would be as many functions
    try:
        planned = filled(_choices._spread(long, torch.float32, w.device))
        if not _runtime.line_kernel(planned, device):
            return None
    except NotImplementedError:
        return None
    # Odd lengths go inside cuFFT too (`_runtime.odd_kernel`), but with a prime above 13
    # its time is told too short: 40 x 255 x 255 takes 11.1 ms, not 7.6.
    inside = normal._even() or all(pow(30030, 64, n) == 0 for n in small)
    ways = ("plain", "callbacks") if inside else ("plain",)
    now = min(_choices.predicted(normal, way, device) for way in ways)
    processors = int(_choices.machine(device).processors)
    cached = len(_counts.lines(planned, processors)) == 1
    most = IN_CACHE if cached else LONGER
    if _choices.predicted(planned, "lines", device) > most * now:
        return None
    made = filled(_on_longer(w.float(), small, long, F.centered))
    made._in_lines = True
    made._whole = getattr(normal, "_whole", False)
    return made


def _on_longer(w: torch.Tensor, small, long, centred: bool) -> torch.Tensor:
    """The transfer function on the ``long`` grid of the convolution that ``w`` is on
    the ``small`` one."""
    axes = tuple(range(-len(small), 0))
    w = w.reshape((*(1,) * (len(small) - w.dim()), *w.shape[-len(small) :]))
    w = w.expand(*small)
    h = torch.fft.ifftn(torch.fft.ifftshift(w, axes) if centred else w)
    for a, n, m in zip(axes, small, long, strict=True):
        if m == n:
            continue
        there = torch.arange(m, device=h.device)
        apart = torch.where(there < n, there, there - m)
        seen = apart > -n  # nothing asks for the others
        h = h.index_select(a, apart % n)
        h *= seen.view(-1, *(1,) * (-a - 1))
    return torch.fft.fftn(h).real.contiguous()


def _taken_on_card(core: Sequence[LinearOperator]) -> bool:
    """Whether a card's passes over a volume take the transforms in ``core``, by their
    lengths and by how many coefficients lie in front of them.  A kernel that makes its
    maps has no plain one behind it for what it refuses."""
    for f in core:
        if type(f) is not FFT:
            continue
        rank = math.prod(f.ishape[1:-3])
        for n in {f.ishape[a] for a in f.axes}:
            if not _runtime.transforms(n):
                return False
            if rank > 1 and not _runtime.series_fits(n, rank, volume=True):
                return False
    return True


def maps_inside(op: LinearOperator, device) -> LinearOperator | None:
    """A product between maps kept as k-space kernels, with the maps made in its
    kernel: on a processor a piece at a time (runtime/cuda/lines/made.cuh), on a card
    where the image is read and written (half_made.cuh).  None where there is no such
    kernel."""
    factors = op._factors()
    C, card = factors[-1], device.type == "cuda"
    if type(C) is not _coils.CoilKernels or len(factors) < 3:
        return None
    if not adjoint_pair(factors[0], C) or len(C.spatial) != 3:
        return None
    core = [f.op if type(f) is _Adjoint else f for f in factors[1:-1]]
    if any(type(f)._emit is LinearOperator._emit for f in core):
        return None  # samples off the grid: _gridded.py
    if card:
        for f in core:
            w = as_given(f) if hasattr(f, "weights") else None
            if torch.is_tensor(w) and w.device != device:
                return None  # streamed in slabs
        if not _taken_on_card(core):
            return None
        C = C.on(device)
    elif len(C.ishape) != 3 or not _cost.made_inside(C.oshape[0], C.ishape):
        return None  # small enough for all maps to be made once and kept
    M = _coils.Made(C)
    if card and M.thin:
        return None
    made = [M.H, *factors[1:-1], M]
    if C.scale is not None:
        S = Diagonal(C.scale, C.ishape)
        made = [S, *made, S]
    made = _product(made)
    if not _runtime.line_kernel(made, device):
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


def series(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator of flat images -- the frames of a cine, which share their
    maps, or slices with maps of their own -- whose patterns are alike along the
    readout, without its transform there and back, which undo each other
    (runtime/cuda/lines/series.cuh): one pass over the image, and no coil's image is
    an array.  Of a pattern, one number a line is kept.  With a temporal basis the
    coefficients lie in front of the images, and of the matrix across them one is kept
    for each line.  Maps kept as k-space kernels are made once and kept, as wherever an
    operator runs whole: those of a slice are no larger than a few images.  None where
    it is not one, or that kernel is missing."""
    card = device.type == "cuda"
    if (_runtime.lines() if card else _runtime.cpu_lines()) is None:
        return None
    factors = normal._factors()
    C = factors[-1]
    kernels = type(C) is _coils.CoilKernels and len(C.spatial) == 2
    served = type(C) is _coils.Served
    if len(factors) < 5 or not (kernels or served or type(C) is Coils):
        return None
    if len(C.ishape) not in (3, 4):
        return None
    if any(getattr(_plain(f)[0], "_live", None) is not None for f in factors):
        return None
    if any(type(_plain(f)[0]) in (_Lines, _LineMix) for f in factors):  # this very form
        return None
    found = planes(factors, lambda f: _alike(f, 2))
    if found is None or found[0] != 2 or len(found[2].axes) != 2:
        return None
    _, _, F, _, between, _ = found
    matrix = between[0] if type(between[0]) is Mix else None
    if matrix is None and len(C.ishape) != 3:
        return None
    lines = C.ishape[-2]
    if card and not _runtime.transforms(lines):
        return None
    if matrix is not None:
        return _with_basis(C, F, matrix, device)
    if not card and not _cost.columned(C.oshape[0], C.ishape):
        return None  # images a core's cache holds: 30 x 192^2, 8 coils 12.7 ms for 11.3
    if 1 not in C._ones and _elsewhere(as_given(C), device):
        return None
    w = _along_lines(between, C.ishape[:2])
    if w is None:
        return None
    w = torch.fft.ifftshift(w, dim=-1) if F.centered else w
    return _one_pass(C, w[..., None].contiguous(), C.ishape, device)


def one_axis(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator of a volume that is undersampled along one axis alone, the
    first or the second, without the transforms along the others: `series`, whose
    kernel sees slices with maps of their own.  Along the second axis the slices are
    the places of the first; along the first there is one, whose readout is all the
    other places.  None where it is not one, or that kernel is missing."""
    card = device.type == "cuda"
    if (_runtime.lines() if card else _runtime.cpu_lines()) is None:
        return None
    axis = _left(normal)
    found = None if axis in (None, 2) else _flat(normal)
    if found is None or found.kernels is not None:
        return None
    lead, C, w = found.lead, normal._factors()[-1], found.between
    maps = as_given(C)
    if lead > 1 or _elsewhere(maps, device) or not maps.is_contiguous():
        return None
    volume, lines = C.ishape[lead:], C.ishape[lead + axis]
    flat = (math.prod(volume[:axis]), lines, math.prod(volume[axis + 1 :]))
    image = (*C.ishape[:lead], *flat)
    if card and not _runtime.transforms(lines):
        return None
    if lead:
        if not takes_with_basis(C.oshape[0], image, device):
            return None
    elif not card and not _cost.columned(C.oshape[0], image):
        return None
    w = w.select(w.dim() - 1 - axis, 0)  # alike along the other one
    w = w.unsqueeze(-2).expand(*w.shape[:-1], *flat[:2])
    w = torch.fft.ifftshift(w, dim=-1) if found.centred else w
    w = w[..., None].contiguous()
    ones = (1,) if lead else ()
    shape = (maps.shape[0], *(1 for _ in ones), *flat, *([2] if C.pairs else []))
    D = _Placed(maps.view(shape), image, C.pairs, ones)
    return _one_pass(D, w, C.ishape, device)


def _one_line(D: Coils, w: torch.Tensor, behind: bool = False) -> LinearOperator:
    """What the kernel of `series` takes, for the images of ``D``: ``w`` is a number
    for each line, or a packed matrix across the coefficients in front of the images,
    or ``behind`` them."""
    basis = len(D.ishape) == 4
    G = FFT(D.oshape, axes=(2 + basis,), centred=False)
    if basis:
        K = _LineMix(w.float() if w.dtype == torch.bfloat16 else w, D.oshape, behind)
    else:
        K = _Lines(w, D.oshape)
    return D.H @ G.H @ K @ G @ D


def _one_pass(D: Coils, w: torch.Tensor, shape, device) -> LinearOperator | None:
    """That for an image of ``shape``, or None where the kernel is missing."""
    made = _one_line(D, w)
    if not _runtime.line_kernel(made, device):
        return None
    if D.ishape != tuple(shape):
        R = Reshape(D.ishape, shape)
        made = R.H @ made @ R
    made._in_lines = made._whole = True  # no coil's image, so nothing for slabs
    return made


def _with_basis(C: Coils, F: FFT, K: Mix, device) -> LinearOperator | None:
    """`series` with the matrix ``K`` across coefficients: always of
    ``(coefficients, images, y, x)``, also where there is one image."""
    rank, *images, lines, nx = C.ishape
    image = (rank, *(images or [1]), lines, nx)
    if not takes_with_basis(C.oshape[0], image, device):
        return None
    if K.places is not None or getattr(K, "pairs", 0):
        return None
    if type(C) is _coils.CoilKernels:
        D = _Kept(C, image)
    else:
        maps = as_given(C)  # (coils, 1 or coefficients, [images,] y, x)[, 2 for pairs]
        # Slices excited together: maps of their own beside a matrix across them.
        each = maps.shape[1] != 1 and maps.stride(1) != 0
        if each and (_elsewhere(maps, device) or rank % maps.shape[1]):
            return None
        maps = maps if each else maps.narrow(1, 0, 1)
        if not images:
            maps = maps.unsqueeze(2)
        elif maps.stride(2) == 0:
            maps = maps.narrow(2, 0, 1)
        ones = tuple(d for d in (1, 2) if maps.shape[d] == 1)
        if 2 not in ones and _elsewhere(maps, device):
            return None
        D = _Placed(contiguous(maps), image, C.pairs, ones)
        D._each = each
    w = as_given(K)[..., 0]
    if D._each and not w.is_complex():
        w = w.to(torch.complex64)  # phases seldom leave it real
    w = w.reshape(w.shape[0], *([1] if not images else []), *w.shape[1:])
    w = w.expand(w.shape[0], image[1], lines)
    w = torch.fft.ifftshift(w, dim=-1) if F.centered else w
    return _one_pass(D, w[..., None].contiguous(), C.ishape, device)


def takes_with_basis(coils: int, image, device) -> bool:
    """Whether `series` takes ``image``, (coefficients, images, y, x), here if its
    pattern is alike along the readout."""
    if len(image) != 4:
        return False
    if device.type == "cuda":
        lines, rank = image[2], image[0]
        return _runtime.lines() is not None and _runtime.series_fits(lines, rank)
    there = device.type == "cpu" and _runtime.cpu_lines() is not None
    return there and _cost.columned_with_basis(coils, image)


def _elsewhere(maps: torch.Tensor, device) -> bool:
    """Whether maps of every slice are in host memory: they go over a slab at a time."""
    return maps.device.type != device.type


def _along_lines(between, shape) -> torch.Tensor | None:
    """The product of patterns that are alike along the readout, one number a
    line; None where it is not real."""
    w = 1.0
    for f in between:
        g, adjoint = _plain(f)
        v = as_given(g)
        v = v.reshape(*_volume(v.shape))[..., 0].expand(shape)
        w = w * (v.conj() if adjoint else v)
    if w.is_complex():
        if bool((w.imag != 0).any()):
            return None
        w = w.real
    return w.float()


def apart(normal: LinearOperator, device) -> LinearOperator | None:
    """A normal operator whose pattern is alike along an axis, without the transform
    along it: the first of `one_axis`, `columns`, `series` and `outermost` that takes
    it.  Moves of whole axes around it, such as a series' axes of size one, stay
    around.  A processor has the general passes for all of these: they leave out the
    transform by themselves, and go over a few places at a time (``places`` in any.cu).
    There ``MRLANG_COLUMNS=1`` asks for the kernels of old."""
    if device.type != "cuda" and os.environ.get("MRLANG_COLUMNS") != "1":
        return None
    factors = normal._factors()
    n = 0
    while len(factors) - 2 * n > 2 and all(
        type(f) in (Reshape, Permute) for f in (factors[n], factors[-1 - n])
    ):
        n += 1
    inner = _product(factors[n:-n]) if n else normal
    if inner.ishape != inner.oshape:
        return None
    ways = one_axis, columns, series, outermost
    made = next((m for way in ways if (m := way(inner, device)) is not None), None)
    if made is None or not n:
        return made
    whole = _product([*factors[:n], made, *factors[-n:]])
    whole._in_lines, whole._whole = made._in_lines, made._whole
    return whole


def _volume(space) -> tuple[int, ...]:
    """Sizes over the volume: an axis in front may not be given at all."""
    return (1,) * (3 - len(space)) + tuple(space)


def _alike(f: LinearOperator, axis: int) -> tuple[int, ...]:
    """The axis of the weights of ``f`` that is ``axis`` of the volume, where
    they are alike along it.  Read off the values where nothing else says so and
    they are there to stay."""
    w, matrix = as_given(f), type(f) is Mix
    at = w.dim() - 3 + axis
    if at < int(matrix):  # not given at all
        return ()
    known = w.shape[at] == 1 != f.oshape[axis - 3]
    known = known or (not matrix and len(f.oshape) - 3 + axis in f._constant)
    lasts = not refilled(_plain(f)[0])
    return (at,) if known or (lasts and _same(w, at)) else ()


#: Bytes that may stay on a device between two solves.
SMALL = 1 << 20


def _left(normal: LinearOperator) -> int | None:
    """The one axis of a volume that needs a transform in ``C.H F.H K F C``, where
    ``K`` is alike along the two others (VolumeIntoPlanes, NormalRules.cpp)."""
    factors = normal._factors()
    if len(factors) < 5 or any(
        getattr(_plain(f)[0], "_live", None) is not None
        or type(f) in (_Lines, _LineMix)
        for f in factors
    ):
        return None
    if len(factors[-1].ishape) < 3:
        return None
    found = planes(factors, lambda f: [d for a in range(3) for d in _alike(f, a)])
    if found is None or len(found[2].axes) != 3 or len(found[5]) != 1:
        return None
    return 3 - found[0] - found[5][0]


def _flat(normal: LinearOperator, axes: Sequence[int] = (2, 1, 0)):
    """The normal operator ``C.H F.H K F C`` of a volume where ``K``, a
    pattern or a matrix across coefficients, is alike along one axis, as a
    ``Flat``; None where it is not one.  The transform may be zero-filled along
    the other axes, and leave out the first: a stack of stars.  The rule is
    VolumeIntoPlanes in NormalRules.cpp.  ``axes``: those of the volume that
    will do, the first of them first.  Kept with the operator until a weight is
    written into, as every solve asks several times and a card has to be waited for."""
    found = normal.__dict__.get("_apart")
    if found is not None:  # made in this form (_encodings._stacked)
        return found if found.order[0] - found.lead in axes else None
    # VolumeIntoPlanes requires at least three input axes. Reject a plane
    # before walking its weights, even on a hit in the layout cache.
    if len(normal.ishape) < 3:
        return None
    factors, key = normal._factors(), ("flat", *axes)
    seen = _written(factors)
    kept = None if seen is None else normal._kept.get(key)
    if kept is None or kept[0] != seen:
        kept = seen, _flattened(factors, axes)
        if seen is not None:
            normal._kept[key] = kept
    return copy.copy(kept[1])  # who has it adds arrays of its own


def _written(factors) -> tuple | None:
    """How often each of the weights has been written into; None where nobody counts,
    or one is learned."""
    out = []
    for f in factors:
        g, _ = _plain(f)
        if live(g) or getattr(g, "_refilled", False):
            return None
        given = [v for v in vars(g).values() if torch.is_tensor(v)]
        spread = vars(g).get("_spread")  # which nobody needs in full here
        given += [] if spread is None else [spread.compact]
        if any(w.is_inference() for w in given):
            return None
        out += [w._version for w in given]
    return tuple(out)


def _flattened(factors, axes: Sequence[int]):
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
        # Flat images alike along their own readout are for `series`.
        if found and found[0] == axis and (axis == 0 or len(found[2].axes) == 3):
            break
    else:
        return None
    _, _, F, fill, between, _ = found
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


def places(normal: LinearOperator, device) -> Flat | None:
    """Another ``Flat`` for a solve of a few places at a time on a card, or None.  A
    volume undersampled along one axis alone (`one_axis`) falls apart along either of
    the others: not along the readout then, whose places lie strided in memory, so
    that the kernel of `series` takes whole pieces of it."""
    if device.type != "cuda" or _runtime.lines() is None:
        return None
    left = _left(normal)
    found = None if left in (None, 2) else _flat(normal, (1 - left,))
    if found is None or found.lead > 1:
        return None
    w, lines = found.between, found.image[-2]
    if not _runtime.transforms(lines):
        return None
    if found.lead and not _runtime.series_fits(lines, found.image[1]):
        return None
    found.straight = True
    made = found.around(found.room(1, "meta"), w)
    return found if _runtime.line_kernel(made, device) else None


class _Again:
    """Something with ``room``, ``around`` and ``between`` whose operator is kept."""

    _few: dict  # that of the last solve, shared by all copies

    def lent(self, to, places: int, device) -> tuple:
        """An array for the maps of so many places, what is alike at all of them and
        the operator between them (``around``), for as long as ``to`` lives.  The
        operator waits for the next solve, with its kernels and plans; the memory of
        maps above ``SMALL`` does not.  Those plans have addresses in them, so they
        serve again where the maps come to lie where they were, as an allocator that is
        asked for the same arrays in the same order nearly always has it."""
        key = places, str(device)
        at, found = self._few.pop(key, (0, None))  # nobody else's meanwhile
        if found is not None:
            maps, between, _ = found
            if not maps.untyped_storage().nbytes():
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
        if maps.numel() * maps.element_size() > SMALL:
            maps.untyped_storage().resize_(0)
        self._done()
        # A large copy on the card is not to stay there.
        small = between.numel() * between.element_size() <= SMALL
        self._few.clear()
        if between is self.between or small:
            self._few[key] = at, found

    def _done(self) -> None:
        """A solve is over."""


class Flat(_Again):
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
        self._few = {}
        #: Whether `around` leaves out the transform along the last axis (`places`).
        self.straight = False

    def said(self, phased: bool = False, folds: bool = False) -> tuple:
        """What runtime/common/arrange.h asks about it (`Product`)."""
        shape = self.coils, self.count
        maps = 0  # of a place, where a whole solve reads them as they lie
        if self.straight and self.kernels is None and self.maps.device.type == "cuda":
            maps = self.coils * self.maps.element_size() * (1 + self.pairs)
            maps *= math.prod(self.image[-2:])
        return self.order, self.image, *shape, maps, 0, False, phased, folds

    def _done(self) -> None:
        self._crossing = None  # it has page-locked memory

    def lying(self, maps: torch.Tensor) -> LinearOperator:
        """``around`` maps that lie in this order for a while (``Lending``): those of
        one operator, so in the next solve they are where its plans have them."""
        key = maps.data_ptr(), str(maps.device)
        if key not in self._few:
            self._few.clear()
            self._few[key] = self.around(maps, self.between)
        return self._few[key]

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
            weighed(room, some.contiguous(), self.pairs, room)

    def _turned(self, phase: torch.Tensor) -> torch.Tensor:
        """A volume with its axes in this order."""
        order = [a - self.lead for a in self.order if a >= self.lead]
        return phase.reshape(self.shape[self.lead :]).permute(order)

    def normal(self) -> LinearOperator:
        """The operator on the image in this order, with a copy of the maps in it."""
        made = self.around(contiguous(self.maps), self.between)
        made._in_lines = True  # only these kernels join the solver's passes
        return made

    def lies(self, phase=None) -> LinearOperator:
        """The operator that reads the maps where they lie, and a ``phase`` as well."""
        maps = self.maps
        if phase is not None:
            maps = maps.view_as(maps)  # one of its own: they are not to keep the phase
            shape = maps.shape[1 : maps.dim() - self.pairs]
            turned = self._turned(phase).to(torch.complex64)
            phase = turned.unsqueeze(1) if self.lead else turned
            phase = phase.resolve_conj().expand(shape)
        made = self.around(maps, self.between, phase)
        made._in_lines = True  # only these kernels join the solver's passes
        return made

    def around(self, maps: torch.Tensor, between, times=None) -> LinearOperator:
        """The operator on as many places as ``maps`` has, every coil ``times`` a
        volume where one is given."""
        image = (maps.shape[1], *self.image[1:])
        full = (self.coils, *image)
        D = _Placed(maps, image, self.pairs, times=times)
        if self.straight:
            w = between[..., 0] if self.lead else between[:, 0].expand(image[0], -1)
            w = torch.fft.ifftshift(w, dim=-1) if self.centred else w
            return _one_line(D, w[..., None].contiguous(), bool(self.lead))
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
    if len(kinds) != 1:
        return None
    now = [
        (id(f._few), a, w if w is None else (w.data_ptr(), w._version))
        for a, f, w in terms
    ]
    kept = normal._kept.get("several")
    if kept is None or kept[0] != now:
        kept = normal._kept["several"] = now, Several(terms)
    return kept[1]


class Several(_Again):
    """What ``several`` found, with what ``Places`` asks of a ``Flat``.  The maps of the
    places at hand, times the weight of each term, lie one term after the other."""

    def __init__(self, terms: list) -> None:
        self.terms, first = terms, terms[0][1]
        self.order, self.image, self.lead = first.order, first.image, first.lead
        self.shape, self.count = first.shape, first.count
        self.coils = len(terms) * first.coils
        # The maps of the next places are asked for here, whatever they are.
        self.kernels = self
        self.corner, self._few = first.corner, {}
        self._once: _Shared | None = None

    def said(self, _phased: bool = False, folds: bool = False) -> tuple:
        return self.order, self.image, self.coils, self.count, 0, 0, True, True, folds

    def lies(self, phase=None) -> LinearOperator:
        """See ``Flat.lies``."""
        from ._algebra import _Block

        terms = []
        for a, f, weight in self.terms:
            if weight is not None and phase is not None:
                weight = weight * phase
            terms.append((a, f.lies(phase if weight is None else weight)))
        return _Block(terms)

    def way(self) -> Several:
        """Itself; or, where the terms share their maps, with one copy of these and the
        weights around the products."""
        maps = [f.maps for _, f, _ in self.terms]
        if self._once is None and maps[0].dtype == torch.complex64:
            if all(_seen(m) == _seen(maps[0]) for m in maps):
                self._once = _Shared(self.terms)
        return self._once or self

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

    @functools.cached_property
    def between(self) -> torch.Tensor:
        return torch.stack([f.between for _, f, _ in self.terms])

    def around(self, maps: torch.Tensor, between: torch.Tensor) -> LinearOperator:
        """The sum of the terms.  They are not compared, as sums are when a user writes
        them: the maps are not there yet."""
        from ._algebra import _Block

        each = zip(self.terms, maps.chunk(len(self.terms)), between, strict=True)
        return _Block([(a, f.around(m, w)) for (a, f, _), m, w in each])


class _Shared(Several):
    """The same terms with one copy of their maps, and a weight of the image each."""

    def room(self, places: int, device) -> torch.Tensor:
        volume = places * math.prod(self.image[self.lead + 1 :])
        coils = self.terms[0][1].coils
        count = (coils + len(self.terms)) * volume
        return torch.empty(count, dtype=torch.complex64, device=device)

    def _apart(self, room: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The maps, and a volume of weights for each term."""
        one = self.terms[0][1]
        volume = room.numel() // (one.coils + len(self.terms))
        places = volume // math.prod(self.image[self.lead + 1 :])
        maps, weights = room.split([one.coils * volume, len(self.terms) * volume])
        plane = self.image[self.lead + 1 :]
        maps = maps.view(one.coils, places, *(1,) * self.lead, *plane)
        return maps, weights.view(len(self.terms), places, *(1,) * self.lead, *plane)

    def fill(self, room: torch.Tensor, first: int, phase=None) -> None:
        maps, weights = self._apart(room)
        one = self.terms[0][1]
        one.fill(maps, first)
        for (_, f, weight), into in zip(self.terms, weights, strict=True):
            given = [f._turned(w) for w in (weight, phase) if w is not None]
            some = [w.narrow(0, first, len(into)) for w in given]
            into.fill_(1)
            for w in some:
                into.mul_(w.reshape(into.shape))

    def around(self, room: torch.Tensor, between: torch.Tensor) -> LinearOperator:
        from ._algebra import _Block

        (maps, weights), terms = self._apart(room), []
        for (a, f, _), weight, w in zip(self.terms, weights, between, strict=True):
            N = f.around(maps, w)
            D = Diagonal(weight, N.ishape)
            terms.append((a, D.H @ N @ D))
        return _Block(terms)


def _seen(maps: torch.Tensor) -> tuple:
    return maps.data_ptr(), maps.shape, maps.stride(), maps.dtype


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
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pinned)
    except RuntimeError:  # no more memory may be page-locked
        return torch.empty(shape, dtype=dtype, device="cpu")


class _Placed(Coils):
    """Coil maps with an axis of places in front of the image's plane, which
    all its coefficients see: ``(coils, places, 1, y, x)``, and the parts last
    for ``pairs``.  Maps that are not in one piece are read as they lie.  ``ones``:
    the axes of the maps that all of the image shares, where others than that.
    ``times``: a volume that multiplies every coil as it is read."""

    def __init__(self, maps, image, pairs: bool, ones=None, times=None) -> None:
        if ones is None:
            ones = (2,) if len(image) == 4 else ()
        self._shared = self._ones = ones
        self.ishape = tuple(image)
        self.oshape = (maps.shape[0], *self.ishape)
        self.weights, self.pairs, self.times = maps, pairs, times
        self._constant = tuple(1 + d for d in self._ones)

    def _argument(self):
        # By the weights it has now: a part for some coils is a copy of this with
        # weights of its own (``_stream``), one tensor for the maps and their adjoint.
        w = self.weights
        if w.is_contiguous() and self.times is None:
            return w
        found = w.__dict__.get("_mrlang_scattered")
        if found is None or found.times is not self.times:
            # An alias: ``w`` does not hold itself.
            found = w.__dict__["_mrlang_scattered"] = Scattered(
                w.view(w.shape), self.times
            )
        return found


class _Kept(Coils):
    """The maps of a slice that are kept as k-space kernels (`CoilKernels`), for the
    coefficients and images ``(coefficients, images, y, x)`` that share them; made once,
    for ``C`` as well."""

    _shared = _ones = (1, 2)
    pairs = False

    def __init__(self, C, image) -> None:
        coils = C.oshape[0]
        self.ishape, self.oshape = tuple(image), (coils, *image)
        self._constant = tuple(range(1, len(image) - 1))
        self._made = _coils.Reshaped(C._bank, (coils, 1, 1, *C.spatial))

    @property
    def weights(self) -> torch.Tensor:
        return self._made.make()

    def _wtype(self) -> str:
        return "tensor<?x1x1x?x?xcomplex<f32>>"

    def _argument(self):
        return self._made
