"""The normal operator of coil maps that are learned: ``C^H K C``, with ``K`` what is
between them, a transform, a mask and the transform back.

Recorded step by step, autograd keeps every coil image twice and runs none of it as
one kernel.  With ``N x = sum_c conj(m_c) K (m_c x)`` and a gradient ``g`` that comes
back,

- to the image goes ``N^H g = sum_c conj(m_c) K^H (m_c g)``,
- to the map ``m_c`` goes ``conj(x) K^H (m_c g) + conj(g) K (m_c x)``,

so that ``N`` runs as the compiled kernel it is for maps that are not learned, and only
the image is kept.

For ``K = K^H``, the same for every coil, the maps' gradient is that kernel too, with
one "coil" and the maps as its images: with ``a = x + s g`` and ``b = x - s g``

    conj(a) K (a m_c) - conj(b) K (b m_c) = 2 s (conj(x) K (g m_c) + conj(g) K (x m_c)),

where ``s`` makes the two equally large, so that nothing cancels.  The other cases take
the two products as they are, a few coils at a time.
"""

from __future__ import annotations

import functools
import itertools
import threading

import torch

from ._autograd import _has_tangent
from ._line_times import LineTimes, LineTimesNormal
from ._linop import Coils, LinearOperator, _Adjoint, _Compose
from ._nufft import NUFFT
from ._real import norm

#: Bytes of coil images at a time on the way back.
TOGETHER = {"cpu": 4 << 20, "cuda": 64 << 20}


def _written(parts) -> list[LinearOperator]:
    """The factors of a product, with those that were products themselves."""
    out = []
    for part in parts:
        kind, inner = part.__dict__.get("_written", (None, ()))
        out += _written(inner) if kind == "product" else [part]
    return out


def _maps(f) -> torch.Tensor | None:
    if type(f) is Coils and not f.pairs:
        return f.__dict__.get("_live")
    return None


def normals(op, parts) -> list[LinearOperator]:
    """``parts`` with learned maps, what is between them and the same maps' adjoint as
    one factor.  Kept with ``op``."""
    if torch._C._are_functorch_transforms_active():  # follows the steps one by one
        return parts
    if "normals" not in op._kept:
        op._kept["normals"] = _joined(parts)
    return op._kept["normals"] or parts


def _joined(parts) -> list[LinearOperator] | None:
    from ._autograd import by_field, live

    flat = _written(parts)
    for i, (f, g) in enumerate(itertools.pairwise(flat)):
        if by_field(f) or by_field(g):
            continue
        if type(f) is type(g) is LineTimes and f.own is g.own:
            if f.adjoint and not g.adjoint:
                N = LineTimesNormal(g.own, g.ishape)
                return [*flat[:i], N, *flat[i + 2 :]]
    first = {}  # a map's adjoint: where it is
    for i, f in enumerate(flat):
        maps = _maps(f.op) if isinstance(f, _Adjoint) else None
        if maps is not None:
            first = {"at": i, "maps": maps}
        elif first and _maps(f) is first["maps"]:
            middle = flat[first["at"] + 1 : i]
            if middle and not any(live(g) for g in middle):
                N = _slabs(middle, f)
                if N is not None:
                    return [*flat[: first["at"]], N, *flat[i + 1 :]]
    return None


def _slabs(middle, C) -> CoilNormal | None:
    """The normal operator, if ``middle`` treats coils alike or one by one."""
    from ._stream import _restrict

    factors = [f for part in middle for f in part._factors()]
    if any(isinstance(getattr(f, "op", f), NUFFT) for f in factors):
        return None  # those have a step of their own (_nufft.live_sense)
    own_adjoint = _is_own_adjoint(factors)
    # As the whole of it runs: a transform to samples and back is a convolution.
    factors = (_Compose(factors) if len(factors) > 1 else factors[0])._factors()
    if not all(f.ishape[:1] == f.oshape[:1] == C.oshape[:1] for f in factors):
        return None
    ways = [_restrict(f, True) for f in factors]
    if any(way is None or not way[0] for way in ways):
        return None
    return CoilNormal(C, factors, [build for _, build in ways], own_adjoint)


def _is_own_adjoint(factors: list) -> bool:
    """Whether the product is written the same from both ends."""

    def mirrored(f, g) -> bool:
        f, g = (g, f) if isinstance(g, _Adjoint) else (f, g)
        return isinstance(f, _Adjoint) and f.op.__dict__ is g.__dict__

    n = len(factors)
    return n % 2 == 0 and all(
        mirrored(factors[i], factors[n - 1 - i]) for i in range(n // 2)
    )


class CoilNormal(LinearOperator):
    """``C^H K C`` with a gradient to the maps."""

    _native = True

    def __init__(self, C: Coils, factors: list, builders: list, own_adjoint) -> None:
        from ._stream import _clone

        self.ishape = self.oshape = C.ishape
        self.maps, self.coils = C._live, C.oshape[0]
        self.shape = C.oshape
        self._live = True
        self.builders = builders
        still = _clone(C)
        del still._live
        self.middle = _Compose(factors) if len(factors) > 1 else factors[0]
        self.whole = still.H @ self.middle @ still
        self.few: dict = {}
        self.one, self.lock = None, threading.Lock()
        self.own_adjoint = own_adjoint

    @functools.cached_property
    def alike(self) -> bool:
        """Whether the maps' gradient is the kernel for a coil."""
        if not self.own_adjoint:
            return False
        self.between(0, 1, False)
        if (1, False) not in self.few:
            return False
        # Not where the image is one array with what is behind it already: it could
        # not be written over.
        a, N = self.by_image(
            torch.empty(self.ishape, dtype=self.maps.dtype, device=self.maps.device)
        )
        ends = [f.op if isinstance(f, _Adjoint) else f for f in N._factors()]
        ends = ends[0], ends[-1]
        return ends[0] is not ends[1] and all(
            isinstance(f, Coils) and f.weights.data_ptr() == a.data_ptr() for f in ends
        )

    def by_image(self, like: torch.Tensor):
        """An array and ``conj(a) K a`` for what it holds, one operator for all of
        them: a new one would look at the array first, longer than it runs."""
        if self.one is None:
            a = torch.empty_like(like)[None]
            A = Coils(a, like.shape)
            A._rewritten = True
            self.one = A.weights[0], A.H @ self.between(0, 1, False) @ A
        return self.one

    def to_maps(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """The maps' gradient in two runs of the kernel for a coil."""
        from ._apply import _run

        size = norm(g)
        s = norm(x) / size if size else 0.0
        if s == 0.0:
            return torch.zeros_like(self.maps)
        out = torch.empty_like(self.maps)
        # Maps that several images share are written out for the kernel, a coil at a
        # time, and get the sum over those images.
        shared = self.maps.shape[1:] != x.shape
        y, whole = torch.empty_like(x), torch.empty_like(x) if shared else None
        with self.lock:
            a, N = self.by_image(x)
            torch.add(x, g, alpha=s, out=a)
            for m, to in zip(self.maps, out, strict=True):
                if shared:
                    to.copy_(_run(N, whole.copy_(m), y).sum_to_size(m.shape))
                elif (seen := _run(N, m, to)) is not to:
                    to.copy_(seen)
            torch.sub(x, g, alpha=s, out=a)
            for m, to in zip(self.maps, out, strict=True):
                m = whole.copy_(m) if shared else m
                to.sub_(_run(N, m, y).sum_to_size(to.shape)).mul_(0.5 / s)
        return out

    def between(self, first: int, count: int, adjoint: bool) -> LinearOperator:
        """``K`` for some coils."""
        key = count, adjoint
        if key in self.few:
            return self.few[key]
        taken = []

        def take(w):
            taken.append(w)
            return w[first : first + count]

        some = [build(count, take) for build in self.builders]
        K = _Compose(some) if len(some) > 1 else some[0]
        K = K.H if adjoint else K
        if not taken:  # the same for all coils
            self.few[key] = K
        return K

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        return _Normal.apply(x, self.maps, self, adjoint)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return self.whole(x)


class _Normal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, maps, own, adjoint: bool):
        ctx.own, ctx.adjoint = own, adjoint
        ctx.save_for_backward(x, maps)
        ctx.save_for_forward(x, maps)
        return (own.whole.H if adjoint else own.whole)(x)

    @staticmethod
    def backward(ctx, g):
        own, (x, maps) = ctx.own, ctx.saved_tensors
        there, back = ctx.adjoint, not ctx.adjoint
        if g is None:
            return None, None, None, None
        if not ctx.needs_input_grad[1]:
            return _Normal.apply(g, maps, own, back), None, None, None
        # Forward AD stays active inside a no-grad reverse sweep. The fast
        # path below writes into scratch with out= and cannot carry tangents.
        if torch.is_grad_enabled() or _has_tangent(x, maps, g):
            K = own.middle
            one, two = (K.H, K) if there else (K, K.H)
            dm = x.conj() * two(maps * g) + g.conj() * one(maps * x)
            return _Normal.apply(g, maps, own, back), dm, None, None
        if own.alike:
            return own.whole(g), own.to_maps(x, g), None, None
        dx, dm = torch.zeros_like(x), torch.empty_like(maps)
        xc, gc = x.conj().resolve_conj(), g.conj().resolve_conj()
        bytes_ = 8 * x.numel()
        some = max(1, TOGETHER.get(x.device.type, 4 << 20) // bytes_)
        for first in range(0, own.coils, some):
            m = maps[first : first + some]
            part = own.between(first, len(m), back)(m * g)
            dx += torch.linalg.vecdot(m, part, dim=0)
            to = dm[first : first + some]
            shared = m.shape != part.shape
            to.copy_(part.mul_(xc).sum_to_size(m.shape))
            part = own.between(first, len(m), there)(m * x)
            if shared:
                to.add_(part.mul_(gc).sum_to_size(m.shape))
            else:
                to.addcmul_(part, gc)
        return dx, dm, None, None

    @staticmethod
    def jvp(ctx, dx, dm, *_):
        own, (x, maps) = ctx.own, ctx.saved_tensors
        N = own.whole.H if ctx.adjoint else own.whole
        K = own.middle.H if ctx.adjoint else own.middle
        out = N(dx) if dx is not None else torch.zeros_like(x)
        if dm is not None:
            out = out + (dm.conj() * K(maps * x) + maps.conj() * K(dm * x)).sum(0)
        return out
