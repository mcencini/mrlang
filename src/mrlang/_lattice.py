"""Regular undersampling by short transforms.

A pattern that repeats every few lines makes places of the image fall on each
other, and nothing else.  So the transform behind it needs only as many
points as there are samples: the image is folded first (``Fold``), and every
transform after that is as many times shorter.  With an acceleration of 8 the
coil images between the passes take an eighth of the memory.

The forward transform along an axis of ``n`` places with every ``p``-th line,
``m = n / p``, places ``r`` and lines ``k`` counted from the centre:

    sum_r x[r] exp(-2 pi i (k0 + p j) r / n)
        = sum_{q < m} exp(-2 pi i j q / m) sum_{r = q mod m} exp(-2 pi i k0 r / n) x[r]

A shift between the lines of two axes (CAIPIRINHA) is a phase of line and
place between the transform along the lines and the fold along the other axis,
or, where the shift is a whole number of places, a table of places that fall on
each other in both axes at once.

In ``A^H A`` a transform along an axis the pattern's weights do not vary along
meets its adjoint and both go.  Partial Fourier leaves the one along its own
axis, an acceleration alone none at all: the unfolding of SENSE, as in
bartorch (src/bartorch/apps/_unfold.py, ``SenseUnfolding``).

The product the user wrote stays as it is: ``stand_in`` gives the one that runs
in its place, when it is planned.  What ``read`` does not find regular takes
the whole transform as before.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from . import _cost, _runtime
from ._call import extension
from ._linop import (
    FFT,
    Diagonal,
    Emitter,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    RealPairs,
    _Adjoint,
    _Compose,
    _once,
    _tensor_type,
    _undone,
    adjoint_pair,
    as_given,
    bare,
    same,
)
from ._rewrite import folded
from ._sampled import Sampled
from ._shape import Reshape


class Fold(LinearOperator):
    """Places that fall on each other added up, each with a phase: the grid
    axes from ``axis`` on become ``short`` ones.  ``onto`` has for every place
    of the long grid the place of the short one it falls on, ``(*long, k)``,
    negative where it falls on none; as many fall on one as on any other, or
    one on some and none on the others (samples that were not taken).
    The adjoint repeats the short grid with the conjugate phases.
    """

    def __init__(
        self,
        onto: torch.Tensor,
        phases: torch.Tensor,
        short: tuple[int, ...],
        ishape,
        axis: int,
    ) -> None:
        k = onto.shape[-1]
        self.ishape, self.axis = tuple(ishape), axis
        long = self.ishape[axis : axis + k]
        if k not in (1, 2) or tuple(onto.shape) != (*long, k) or len(short) != k:
            raise ValueError(f"a table of {tuple(onto.shape)} does not fold {long}")
        if tuple(phases.shape) != long:
            raise ValueError(f"phases of {tuple(phases.shape)} do not fit {long}")
        self.oshape = (*self.ishape[:axis], *short, *self.ishape[axis + k :])
        flat = onto[..., 0].long()
        if k == 2:
            flat = torch.where(flat < 0, flat, flat * short[1] + onto[..., 1])
        flat, falls = flat.flatten(), math.prod(short)
        places = (flat >= 0).nonzero().flatten()
        order = places[torch.argsort(flat[places], stable=True)]
        many = max(order.numel() // falls, 1)
        if order.numel() < falls and bool((flat[order].diff() > 0).all()):
            taken = torch.full((falls,), -1)
            taken[flat[order]] = order
            order = taken
        elif many * falls != order.numel() or not torch.equal(
            flat[order], torch.arange(falls).repeat_interleave(many)
        ):
            raise ValueError("not every place of the short grid gets as many")
        order = order.reshape(falls, many).T.reshape(many, *short)
        to = torch.stack(torch.unravel_index(order.clamp(min=0), long), -1)
        to[order < 0] = -1
        self.to_places = to.to(torch.int32).contiguous()
        self.onto = onto.to(torch.int32).contiguous()
        self.phases = phases.to(torch.complex64).contiguous()
        #: Whether a place of the short grid may get none.  The adjoint does not
        #: ask: it goes by ``onto``.
        self.partial = bool((order < 0).any())

    @property
    def many(self) -> int:
        """How many places fall on one."""
        return self.to_places.shape[0]

    def _emit(self, e: Emitter) -> str:
        i32 = torch.int32
        types = [
            _tensor_type(self.to_places.dim(), i32),
            _tensor_type(self.onto.dim(), i32),
            _tensor_type(self.phases.dim(), self.phases.dtype),
        ]
        names = [
            e.weight(w, t)
            for w, t in zip(
                (self.to_places, self.onto, self.phases), types, strict=True
            )
        ]
        flag = ", partial" if self.partial else ""
        return e.emit(
            f"mri.fold {', '.join(names)} {{axis = {self.axis}{flag}}} : "
            f"{', '.join(types)} as {self.type}"
        )

    def _split(self, present: bool):
        """A slab of the leading axis (coils), which is not folded."""
        if not present or self.axis == 0:
            return None
        from ._stream import _clone, _here

        return True, lambda n, take, f=self: _clone(
            f,
            to_places=_here(take, f.to_places),
            onto=_here(take, f.onto),
            phases=_here(take, f.phases),
            ishape=(n, *f.ishape[1:]),
            oshape=(n, *f.oshape[1:]),
        )


# Reading a pattern ---------------------------------------------------------


@dataclass(frozen=True)
class Lattice:
    """Lines ``first + p j`` along one axis; along the other, at line ``j``,
    ``start + step j + spacing i`` (all modulo the grid)."""

    grid: tuple[int, int]  # (the other axis, the lines)
    spacing: int
    start: int
    step: int
    p: int
    first: int
    weights: torch.Tensor  # (i, j): what the pattern holds there

    @property
    def fold(self) -> int:
        return self.spacing * self.p

    @property
    def short(self) -> tuple[int, int]:
        return self.grid[0] // self.spacing, self.grid[1] // self.p

    @property
    def together(self) -> bool:
        """Whether a line further on is a whole number of places aside, so
        that both axes fold at once."""
        return self.step * self.short[1] % self.spacing == 0

    @property
    def varies(self) -> tuple[bool, bool]:
        w = self.weights
        return bool((w != w[:1]).any()), bool((w != w[:, :1]).any())

    def held(self) -> torch.Tensor:
        """The places of the samples on the grid, ``(i, j)`` each."""
        i, j = (torch.arange(m) for m in self.short)
        other = (self.start + self.step * j + self.spacing * i[:, None]) % self.grid[0]
        return other, (self.first + self.p * j).expand_as(other)


def read(pattern: torch.Tensor) -> Lattice | None:
    """The coarsest lattice the samples of ``pattern``, ``(other, lines)``, lie
    on and that fits the grid; None where they need them all.  Samples of the
    lattice may be missing: they are zeros of its weights."""
    pattern = pattern.to("cpu")
    n1, n2 = pattern.shape
    sampled = pattern != 0
    lines = sampled.any(0).nonzero().flatten().tolist()
    if not lines:
        return None
    p = math.gcd(n2, *(y - lines[0] for y in lines))
    first, starts, spacing = lines[0] % p, [], n1
    for y in lines:
        at = sampled[:, y].nonzero().flatten()
        starts.append(int(at[0]))
        spacing = math.gcd(spacing, *(at - at[0]).tolist())
        if p * spacing == 1:
            return None
    while spacing > 1:
        for step in range(spacing):
            if all(
                (z - starts[0] - step * ((y - lines[0]) // p)) % spacing == 0
                for y, z in zip(lines, starts, strict=True)
            ):
                break
        else:  # no even step: a coarser reading fails, a finer one may do
            spacing = next(
                (d for d in range(spacing // 2, 0, -1) if spacing % d == 0), 1
            )
            continue
        break
    if spacing == 1:
        step = 0
    if p * spacing == 1:
        return None
    start = (starts[0] - step * ((lines[0] - first) // p)) % spacing
    found = Lattice((n1, n2), spacing, start, step, p, first, pattern)
    other, line = found.held()
    return Lattice(
        (n1, n2), spacing, start, step, p, first, pattern[other, line].to(torch.float32)
    )


# Products ------------------------------------------------------------------


def _turn(cycles: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """``scale exp(-2 pi i cycles)``."""
    angle = -2 * math.pi * (cycles % 1)
    return torch.polar(torch.full_like(angle, scale), angle).to(torch.complex64)


class _Regular:
    """Weights of ``shape`` on a lattice whose grid is ``axes`` (the other, the
    lines): neighbours, in either order, or the lines alone.  And the folds its
    short transforms take."""

    def __init__(self, found: Lattice, shape, axes: tuple[int | None, int]) -> None:
        self.found, self.shape, self.axes = found, tuple(shape), axes
        self.together = found.together
        self._made: dict = {}
        n1, n2 = found.grid
        r1, r2 = (torch.arange(n, dtype=torch.float64) - n // 2 for n in found.grid)
        r1 = r1[:, None]
        k1, k2 = found.start - n1 // 2, found.first - n2 // 2
        self.r = r1.long().expand(n1, n2), r2.long().expand(n1, n2)
        self.p1, self.p2 = k1 * r1 / n1, k2 * r2 / n2

    def _fold(self, onto, cycles, scale, short, shape) -> Fold:
        a1, a2 = self.axes
        onto = torch.stack(onto, -1)
        if a1 is None:
            return Fold(
                onto[0, :, 1:],
                _turn(cycles.expand(onto.shape[:-1])[0], scale),
                short[1:],
                shape,
                a2,
            )
        phases = _turn(cycles.expand(onto.shape[:-1]), scale)
        if a1 > a2:
            onto, phases = onto.transpose(0, 1).flip(-1), phases.T
            short = short[::-1]
        return Fold(onto, phases, short, shape, min(self.axes))

    def both(self) -> Fold:
        """Both axes at once (``Lattice.together``)."""
        f = self.found
        m1, m2 = f.short
        r1, r2 = self.r
        q1 = r1 % m1
        q2 = (r2 + f.step * (torch.div(r1 - q1, m1)).long() * m2 // f.spacing) % m2
        return self._fold(
            (q1, q2), self.p1 + self.p2, f.fold**-0.5, f.short, self.shape
        )

    def lines(self) -> Fold:
        """The axis of the lines alone."""
        f, (_, a2) = self.found, self.axes
        m2 = f.short[1]
        return Fold(
            (self.r[1][0] % m2)[:, None],
            _turn(self.p2, f.p**-0.5),
            (m2,),
            self.shape,
            a2,
        )

    def other(self, weighted: bool = False) -> Fold:
        """The other axis, after the transform along the lines: the phase of
        where each line starts, and with ``weighted`` the root of the weight all
        its samples have."""
        f = self.found
        (m1, m2), n1 = f.short, f.grid[0]
        j = torch.arange(m2)
        r1 = self.r[0][:, :1]
        cycles = (f.start + f.step * j - n1 // 2) * r1.double() / n1
        onto = ((r1 % m1).expand(n1, m2), j.expand(n1, m2))
        shape = [m2 if a == self.axes[1] else n for a, n in enumerate(self.shape)]
        fold = self._fold(onto, cycles, f.spacing**-0.5, f.short, tuple(shape))
        if weighted:
            weights = f.weights[0].sqrt()
            w = weights if self.axes[0] < self.axes[1] else weights[:, None]
            fold.phases = (fold.phases * w).contiguous()
        return fold

    def samples(self) -> Fold:
        """The samples out of a whole k-space, times the pattern."""
        f = self.found
        onto = torch.full((*f.grid, 2), -1)
        phases = torch.zeros(f.grid)
        at = f.held()
        m1, m2 = f.short
        onto[at] = torch.stack(
            torch.meshgrid(torch.arange(m1), torch.arange(m2), indexing="ij"), -1
        )
        phases[at] = f.weights
        a1, a2 = self.axes
        phases = phases.to(torch.complex64)
        if a1 is None:
            return Fold(onto[0, :, 1:], phases[0], (m2,), self.shape, a2)
        short = f.short
        if a1 > a2:
            onto, phases, short = onto.transpose(0, 1).flip(-1), phases.T, short[::-1]
        return Fold(
            onto.contiguous(), phases.contiguous(), short, self.shape, min(a1, a2)
        )

    def part(self, of: str, weighted: bool) -> Fold:
        """A fold by the name the rules have for it, made once."""
        if (of, weighted) not in self._made:
            make = getattr(self, of)
            self._made[of, weighted] = make(True) if weighted else make()
        return self._made[of, weighted]

    def why(self) -> str:
        """The line ``plan()`` adds."""
        f = self.found
        moved = ", shifted from line to line" if f.step else ""
        return (
            f"a regular pattern, one line in {f.fold}{moved}: the places of the "
            "image that fall on each other are added before the transform"
        )

    def held(self, shape) -> Diagonal:
        """The weights on the short grid, over its axes and those after."""
        a1, a2 = self.axes
        w, first = self.found.weights, a2
        if a1 is None:
            w = w[0]
        else:
            w, first = (w, a1) if a1 < a2 else (w.T, a2)
        behind = len(shape) - first - w.dim()
        return Diagonal(w.reshape(*w.shape, *(1,) * behind), shape)


class _Listed(_Regular):
    """A lattice whose samples are given one after the other (``Sampled``), not on
    the grid: they go from and to the short transforms by a table of their own, so
    the whole k-space is never held."""

    def __init__(self, found: _Regular, S: Sampled, weights) -> None:
        super().__init__(found.found, found.shape, found.axes)
        self.listed, self.weights = S, weights

    def samples(self) -> Fold:
        f, (a1, a2) = self.found, self.axes
        # Where on the short grid each place of the whole one is.
        grid = torch.full(f.grid, -1)
        grid[f.held()] = torch.arange(math.prod(f.short)).reshape(f.short)
        if a1 is not None and a1 > a2:
            grid = grid.T
        at = _from_list(self.listed, grid)
        i, j = at.div(f.short[1], rounding_mode="floor"), at % f.short[1]
        j[at < 0] = -1
        if a1 is None:
            onto, short, first = j[:, None], f.short[1:], a2
        else:
            onto, short = ((i, j), f.short) if a1 < a2 else ((j, i), f.short[::-1])
            onto, first = torch.stack(onto, -1)[None], min(self.axes)
        return _list_fold(self.listed, self.weights, onto, short, self.shape, first)


def _from_list(S: Sampled, grid: torch.Tensor) -> torch.Tensor:
    """What ``grid`` has at each place ``S`` lists; -1 for padding."""
    place = S._table[0].long().cpu()
    at = grid.reshape(-1)[place.clamp(min=0)]
    at[place < 0] = -1
    return at


def _list_fold(S: Sampled, weights, onto, short, shape, first: int) -> Fold:
    """The fold from the samples ``S`` lists, ``(1, count)`` in place of the two
    axes of a grid from ``first`` on, or ``(count,)`` of one."""
    count = len(onto) if onto.dim() == 2 else onto.shape[1]
    phases = (
        torch.ones(count)
        if weights is None
        else weights.detach().cpu().reshape(-1).conj().resolve_conj()
    )
    phases = phases.reshape(onto.shape[:-1])
    fold = Fold(onto, phases, short, (*shape[:first], *onto.shape[:-1], *S.rest), first)
    fold.partial &= S.adjoint
    return fold


def _listed(factors: list, i: int) -> tuple[_Listed, range] | None:
    """The lattice of the samples ``factors[i]`` lists, beside the transform on
    whose grid they lie, and which factors it stands for: patterns between the two
    (the mask of ``Grappa``) count as weights of the samples."""
    S = factors[i]
    if type(S) is not Sampled or S.basis is not None or hasattr(S, "_live"):
        return None
    lead, adjoint = len(S.batch), S.adjoint
    if S.d > 2 or len(S.spatial) != S.d + 1:
        return None
    place, reached, _, order = S._table
    if len(reached) != len(order):
        return None  # a place sampled twice
    step = -1 if adjoint else 1
    if 0 <= i - step < len(factors) and type(factors[i - step]) is Sampled:
        return None  # a normal: its function on the grid is made otherwise
    axes = tuple(range(lead, lead + S.d))
    weights, inside = S.weights, i + step
    while 0 <= inside < len(factors) and (w := _pattern(factors[inside])) is not None:
        if not set(w[1]) <= set(axes):
            return None
        full = [n if a in w[1] else 1 for a, n in zip(axes, S.spatial, strict=False)]
        values = w[0].reshape(full).expand(S.spatial[: S.d]).reshape(-1)
        values = values[place.long().clamp(min=0).cpu()].reshape(S._entries)
        if not bool((values == 1).all()):
            weights = values if weights is None else weights.detach().cpu() * values
        inside += step
    if not 0 <= inside < len(factors) or not _whole(_plainly(factors[inside])):
        return None
    if isinstance(factors[inside], _Adjoint) != adjoint:
        return None
    pattern = torch.zeros(math.prod(S.spatial[: S.d]))
    pattern[place[order.long()].long().cpu()] = 1
    found = _on_grid(pattern.reshape(S.spatial[: S.d]), axes, (*S.batch, *S.spatial))
    if found is None:
        return None
    span = range(inside + 1, i + 1) if adjoint else range(i, inside)
    return _Listed(found, S, weights), span


def _listed_runs(factors: list) -> list[tuple] | None:
    """The factors with each list of samples on a lattice as one, beside those it
    stands for; None where there is none."""
    out: list[tuple] = [(f, [f]) for f in factors]
    some = False
    for i in reversed(range(len(factors))):
        found = _listed(factors, i) if type(factors[i]) is Sampled else None
        if found is not None:
            regular, span = found
            out[span.start : span.stop] = [(regular, factors[span.start : span.stop])]
            some = True
    return out if some else None


def _made(found: list, device=None) -> list[LinearOperator] | None:
    """The operators ``_rewrite.folded`` names; the product is ``found``, with
    the patterns in place of their numbers.  None where a step along the readout is no
    convolution; ``device``: whose lengths that would have."""
    from ._algebra import _Scale

    out: list[LinearOperator] = []
    transforms: dict = {}
    for f in reversed(found):  # a short transform has the size of what it reads
        if isinstance(f, LinearOperator):
            out.append(f)
        elif isinstance(f[0], tuple):
            axes, centred, adjoint = f
            key = out[-1].oshape, axes, False, centred
            F = transforms.setdefault(key, FFT(*key))
            out.append(F.H if adjoint else F)
        elif f[1] == "convolved":
            step, _, axes, weights = f
            made = _convolution(step, weights, axes, out[-1].oshape, device)
            if made is None:
                return None
            out += made[::-1]
        elif f[1] == "held":
            regular, _, one = f
            if not one:
                out.append(regular.held(out[-1].oshape))
            elif (number := float(regular.found.weights.flatten()[0])) != 1:
                out.append(_Scale(number, regular.shape))
        else:
            regular, of, weighted, adjoint = f
            B = regular.part(of, weighted)
            S = getattr(regular, "listed", None) if of == "samples" else None
            if S is not None and not adjoint and S.ishape != B.ishape:
                out.append(Reshape(B.ishape, S.ishape))
            out.append(B.H if adjoint else B)
            if S is not None and adjoint and S.oshape != B.ishape:
                out.append(Reshape(S.oshape, B.ishape))
    return out[::-1]


# Finding them in a product -------------------------------------------------


def _pattern(f: LinearOperator) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """The real weights of a pointwise factor with only the axes they vary
    along, and those axes; None where it is no pattern over one or two."""
    f = f.op if isinstance(f, _Adjoint) else f
    if not isinstance(f, Multiply) or f.ishape != f.oshape or f.pairs:
        return None
    if getattr(f, "_rewritten", False):  # what is read now does not last
        return None
    w = as_given(f)
    if w.is_complex():
        return None
    lead = len(f.oshape) - w.dim()
    axes = [a for a in range(lead, len(f.oshape)) if a not in f._constant]
    for a in range(len(f.oshape) - 1, lead - 1, -1):
        if a in axes and len(axes) > 1:  # given in full: does it vary?
            v = w.movedim(a - lead, 0)
            if bool((v == v[:1]).all()):
                axes.remove(a)
    if not 1 <= len(axes) <= 2:
        return None
    at = tuple(slice(None) if a in axes else 0 for a in range(lead, len(f.oshape)))
    return w[at].detach().to("cpu", torch.float32), tuple(axes)


def _dense(f: LinearOperator) -> bool:
    """Whether a factor leaves no sample out: a pattern needs one that does.
    Asked once, where the weights are; a series has dense ones per image."""
    f = f.op if isinstance(f, _Adjoint) else f
    if not isinstance(f, Multiply) or f.ishape != f.oshape:
        return True  # coil maps too, which may not even be made yet
    w = as_given(f)
    return w.is_complex() or bool(w.all())


def _whole(F: LinearOperator) -> bool:
    """Whether short transforms could stand in for this one.  Asked before any
    weights are read: a series has an encoding, and dense weights, per image."""
    return type(F) is FFT and F.centered and F._forward is None


def regular(patterns: list[LinearOperator]) -> _Regular | None:
    """The lattice of the product of pointwise factors, of the readings along
    either axis the one that transforms least."""
    whole, axes = None, None
    for found in map(_pattern, patterns):
        if found is None or (axes is not None and found[1] != axes):
            return None
        whole, axes = found[0] if whole is None else whole * found[0], found[1]
    return _on_grid(whole, axes, patterns[0].oshape)


def _on_grid(whole: torch.Tensor, axes: tuple[int, ...], shape) -> _Regular | None:
    """The lattice of a pattern over one or two ``axes`` of ``shape``."""
    if len(axes) == 1:
        got = read(whole[None])
        return None if got is None else _Regular(got, shape, (None, axes[0]))
    if axes[1] != axes[0] + 1:
        return None
    best, least = None, (math.inf,)
    for w, at in ((whole, axes), (whole.T, axes[::-1])):
        got = read(w)
        if got is None:
            continue
        a, b = got.varies
        if got.together and (got.step == 0 or not a):
            cost = (a + b) / got.fold
        else:
            cost = (1 + a / got.spacing) / got.p
        # Of equals the one whose lines, transformed first, are fewer.
        key = cost, -got.fold, -got.p
        if key < least:
            best, least = _Regular(got, shape, at), key
    return best


def _of_pairs(op: _Compose, device: torch.device) -> LinearOperator | None:
    """The normal operator of a real image on its pairs, ``R.H @ N @ R``, as filters in
    the memory of the image (``_real_filter``), which a solver takes as well.  Looked
    for again once a weight was written into: whether a function of frequency keeps an
    image real is read from its values."""
    factors = op._factors()
    if len(factors) < 3 or type(factors[-1]) is not RealPairs:
        return None
    from . import _layout, _real_filter  # made on top of this module

    first, R = factors[0], factors[-1]
    if type(first) is not _Adjoint or not same(first.op, R) or R.scale is not None:
        return None
    if (seen := _layout._written(factors)) is None:
        return None
    key = "pairs", device
    if op._kept.get(key, (None,))[0] != seen:
        made = None
        if _alike_back(factors[1:-1]):
            made = _real_filter.of(_Compose(factors[1:-1], simple=True), R, device)
        op._kept[key] = seen, made
    return op._kept[key][1]


def _alike_back(factors: Sequence[LinearOperator]) -> bool:
    """Whether a product is its own adjoint by its form: each factor is the adjoint of
    the one as far from the other end, and one in the middle is a real weight."""
    for f, g in zip(factors, factors[::-1], strict=True):
        if f is not g and _undone(f, g):
            continue
        a, b = (_plainly(v) for v in (f, g))
        if not (same(a, b) and isinstance(a, Diagonal)):
            return False
        w = as_given(a)
        if not isinstance(w, torch.Tensor) or w.is_complex():
            return False
    return True


def stand_in(op: LinearOperator, device: torch.device, dtype=torch.complex64):
    """What runs in place of ``op`` on ``device``: the same product with short
    transforms where a regular pattern allows them, and with ramp resampling on
    the acquired lines alone, else ``op``."""
    if type(op) is not _Compose or dtype != torch.complex64:
        return op
    if (gridded := ("gridded", device)) not in op._kept:
        from . import _gridded

        made = op._kept[gridded] = _gridded.whole(op, device)
        if made is not None:  # it stands in for itself, or each look makes another
            made._kept.update({gridded: None, ("short", device): None})
    if op._kept[gridded] is not None:
        return op._kept[gridded]
    if (filters := _of_pairs(op, device)) is not None:
        return filters
    if _cost.shortened(device) is False or getattr(op, "_in_lines", False):
        return op
    key = "short", device
    if key not in op._kept and any(
        getattr(_plainly(f), "_refilled", False) for f in op._factors()
    ):  # the pattern of the next frame need not be this regular one
        op._kept[key] = None
    if key not in op._kept:
        from . import _layout  # made on top of this module

        with torch.device("cpu"):  # patterns are read there, whatever the default
            made = (
                _convolved(op, device)
                or _between_lists(op, device)
                or _shortened(op, device, _with_bands)
                or _layout.shortened(op, device)
                or _layout.one_way(op, device)
                or _shortened(op, device)
                or _layout.apart(op, device)
            )
            if made is not None or device.type == "cuda":
                made = _layout.maps_inside(made or op, device) or made
            some = _on_lines(made or op)
            if some is not None and made is not None:
                some._short_why = getattr(made, "_short_why", None)
            made = some or made
            if made is None:
                from . import _indexed

                made = _indexed.stand_in(op, device)
        if not getattr(made, "_in_lines", False):
            made = _layout.longer(made or op, device) or made
        if made is None:
            from . import _items

            made = _items.without_ones(op, device, dtype)
        if made is not None and not same(
            made, op
        ):  # the trial compares both (``_composed._forms``)
            made.__dict__["_given"] = bare(op)
        op._kept[key] = made
    return op._kept[key] or op


class _Bands:
    """Slices excited together, each with a phase that depends on the line, seen on
    every ``p``-th line: the row ``w`` of ``Mix``, ``(bands, lines)``, behind the
    transform.  The bands are the grid's other axis, of which one sample is taken
    a line, so the folds are those of ``_Regular``; but the phases need not be
    those of a transform along the bands.

    The readout is then transformed once a coil, not once a band, and the lines
    of a band by ``p`` times fewer points."""

    together = False  # a line further on is no whole number of places aside

    def __init__(self, w: torch.Tensor, found: Lattice, shape, axis: int) -> None:
        self.w, self.found, self.shape, self.axis = w, found, tuple(shape), axis
        self.regular = _Regular(found, shape, (None, axis + 1))
        self.at = found.held()[1][0]  # the lines of the lattice
        self.m = len(self.at)
        self._made: dict = {}
        self.shift, self.size = self._shifts()
        #: What the rules ask (``SlicesTogether`` in NormalRules.cpp).
        self.moved = self.shift is not None
        self.even = self.moved and bool((self.size[0] == self.size[0][0]).all())

    def _shifts(self):
        """By how many places of the short grid each band is moved, where its
        phase runs evenly over the lines and by whole places; and its weight on
        every line, and the phase it starts with."""
        w = self.w[:, self.at].to(torch.complex128)
        size = w.abs()
        j = torch.arange(self.m)
        on = size[0] > 0
        if not bool(on.any()) or bool(((size > 0) != on).any()):
            return None, None
        i = j[on]
        # The angle from line to line, first roughly and then over all of them.
        if len(i) < 2 or int(i.diff().max()) > 1:
            return None, None
        u = w[:, on] / size[:, on]
        turn = torch.angle((u[:, 1:] * u[:, :-1].conj()).sum(1)) / (2 * math.pi)
        shift = (turn * self.m).round()
        angle = 2 * math.pi * shift[:, None] * j / self.m
        moved = torch.polar(torch.ones_like(angle), angle)
        start = (u * moved[:, on].conj()).mean(1)
        off = (start[:, None] * moved * size[0] - w).abs().max()
        # What single precision leaves of the phases of some hundred turns.
        if float(off) > 3e-5 * float(size.max()):
            return None, None
        return shift.long(), (size[0], start)

    def lines(self) -> Fold:
        return self.regular.lines()

    def bands(self) -> Fold:
        """The bands added up on each line, with their weights."""
        count, shape = len(self.w), list(self.shape)
        shape[self.axis + 1] = self.m
        onto = torch.zeros(count, self.m, 2, dtype=torch.long)
        onto[..., 1] = torch.arange(self.m)
        return Fold(onto, self.w[:, self.at], (1, self.m), shape, self.axis)

    def samples(self) -> Fold:
        """The lines of the lattice out of all of them."""
        n = self.w.shape[1]
        onto = torch.full((1, n, 2), -1)
        onto[0, self.at, 0], onto[0, self.at, 1] = 0, torch.arange(self.m)
        shape = list(self.shape)
        shape[self.axis] = 1
        return Fold(onto, torch.ones(1, n), (1, self.m), shape, self.axis)

    def both(self) -> Fold:
        """Bands and lines at once: a phase that moves a band by whole places."""
        places, phases = self.regular.r[1][0], self.regular.p2.flatten()
        onto = torch.zeros(len(self.w), len(places), 2, dtype=torch.long)
        onto[..., 1] = (places - self.shift[:, None]) % self.m
        phases = _turn(phases, self.found.p**-0.5) * self.size[1][:, None]
        return Fold(onto, phases, (1, self.m), self.shape, self.axis)

    def part(self, of: str, weighted: bool) -> Fold:
        """A fold by the name the rules have for it, made once."""
        if (of, weighted) not in self._made:
            fold = self._made[of, weighted] = getattr(self, of)()
            if weighted and (scale := float(self.size[0][0])) != 1:
                fold.phases = (fold.phases * scale).contiguous()
        return self._made[of, weighted]

    def held(self, shape) -> Diagonal:
        """The squared weight of each line, over the lines and what is after."""
        size = self.size[0].square().float()
        behind = len(shape) - self.axis - 2
        return Diagonal(size.reshape(1, -1, *(1,) * behind), shape)

    def why(self) -> str:
        return (
            f"one line in {self.found.p}, and {len(self.w)} slices that are told "
            "apart by a phase on each line: the readout is transformed once for "
            "all of them, and a slice has transforms as short as its lines are few"
        )


class _ListedBands(_Bands):
    """``_Bands`` whose lines are given one after the other, as in ``_Listed``."""

    def __init__(self, M: _Bands, S: Sampled) -> None:
        super().__init__(M.w, M.found, M.shape, M.axis)
        self.listed = S

    def samples(self) -> Fold:
        grid = torch.full((self.w.shape[1],), -1)
        grid[self.at] = torch.arange(self.m)
        j = _from_list(self.listed, grid)
        onto = torch.stack((j.clamp(max=0), j), -1)[None]
        S = self.listed
        return _list_fold(S, S.weights, onto, (1, self.m), self.shape, self.axis)


def _bands(M: LinearOperator, F: LinearOperator) -> _Bands | None:
    """What is known of ``M @ F`` where that is slices excited together."""
    if not isinstance(M, Mix) or M.packed or M.places is not None or not _whole(F):
        return None
    w, a = M.weights, M.axis
    if w.dim() < 3 or w.shape[0] != 1 or w.shape[1] < 2 or a + 1 not in F.axes:
        return None
    if min(F.axes) <= a or w.dim() - 2 != len(M.ishape) - a - 1:
        return None
    if getattr(M, "_rewritten", False) or w.dtype not in (
        torch.complex64,
        torch.complex128,
        torch.float32,
    ):
        return None
    row = w[(0, slice(None), slice(None), *(0,) * (w.dim() - 3))]
    if w.dim() > 3 and not bool(
        (w[0] == row.reshape(*row.shape, *(1,) * (w.dim() - 3))).all()
    ):
        return None
    row = row.detach().cpu().to(torch.complex64)
    found = read((row != 0).any(0)[None].float())
    return None if found is None else _Bands(row, found, M.ishape, a)


def _alike(f: Mix, g: Mix) -> bool:
    """Whether two matrices are the same."""
    if f is g:
        return True
    if f.ishape != g.ishape:
        return False
    v, w = f.weights, g.weights
    same = v.data_ptr() == w.data_ptr() and v.shape == w.shape
    return same and v.stride() == w.stride() and v.dtype == w.dtype and f.axis == g.axis


def _used(f: LinearOperator, behind: bool) -> torch.Tensor | None:
    """The lines, all axes but the last, of the side of ``f`` that is its input
    (``behind``: ``f`` is applied next) or its output on which it has a weight
    that is not zero.  None where that is not known, or lasts for one call."""
    adjoint = isinstance(f, _Adjoint)
    g = f.op if adjoint else f
    mix = isinstance(g, Mix) and not g.packed and g.places is None
    if not mix and not (isinstance(g, Multiply) and not g.pairs):
        return None
    if getattr(g, "_rewritten", False):
        return None
    w = as_given(g)
    shape = g.ishape if behind != adjoint else g.oshape
    if mix:
        rank = len(shape)
        if w.dim() < 4 or w.dim() - 2 != rank - g.axis - 1:
            return None  # a matrix for every place, or not one by line
        # (out, in, trailing): over the axis the matrix takes away.
        w = (_once(w, 2) != 0).any(0 if shape is g.ishape else 1)
    elif g.ishape != g.oshape:
        return None  # coil maps
    else:
        w = _once(w)
    on = (w != 0).any(-1)
    return on.expand(shape[:-1]).cpu()


def _on_lines(op: LinearOperator) -> LinearOperator | None:
    """``op`` with its steps along the readout (ramp resampling) on the lines
    alone that the sampling next to them keeps, there being any it leaves out.
    The lines left out are multiplied by zero in the product."""
    factors = op._factors()
    if not any(hasattr(f, "_on_lines") for f in factors):
        return None
    out, changed = list(factors), False
    for i, f in enumerate(factors):
        if not hasattr(f, "_on_lines") or len(f.ishape) < 3:
            continue
        used = None
        for way in (-1, 1):  # what is applied next, and what was before
            shape = f.oshape if way < 0 else f.ishape
            k = i + way
            while 0 <= k < len(factors) and isinstance(factors[k], Reshape):
                k += way
            if not 0 <= k < len(factors):
                continue
            near = factors[k].ishape if way < 0 else factors[k].oshape
            if near[-1] != shape[-1] or math.prod(near) != math.prod(shape):
                continue
            on = _used(factors[k], way < 0)
            if on is not None:
                on = on.reshape(shape[:-1]).any(0)
                used = on if used is None else used & on
        if used is not None and not bool(used.all()):
            out[i], changed = f._on_lines(used), True
    return _Compose(out) if changed else None


#: A frame is read by its lines where they are at most this part of the grid.
_FEW = 3 / 4


def _convolution(step, weights, axes, shape, device) -> list | None:
    """``F^H (prod weights) R F`` for the matrix ``R`` of a ``step`` along the readout,
    on images of ``shape``, ``F`` centred over ``axes``: transforms zero-filled at the
    end of the readout and one function between them, the last factor applied first.
    None where ``R`` gives no convolution.  Samples off the grid along the readout alone
    do, exactly (Fessler et al., IEEE Trans Signal Process, 2005, 53, 3393)."""
    n, last = step.ishape[-1], len(shape) - 1
    if n < 2 or n != shape[-1] or step.oshape != step.ishape or axes[-1] != last:
        return None
    grid = _runtime.line_grid((n,)) if device.type == "cuda" else ()
    size = grid[0] if grid else _cost.zero_filled(n, _runtime.fft_library())
    R = step.matrix.to("cpu", torch.complex64).contiguous()
    by = torch.empty(size, dtype=torch.float32)
    if not extension().readout_convolution(R.data_ptr(), n, size, by.data_ptr()):
        return None
    for w, along in map(_pattern, weights):
        w = w.reshape([m if a in along else 1 for a, m in enumerate(shape)])
        by = by * torch.fft.ifftshift(w, dim=axes)
    while by.dim() > 1 and by.shape[0] == 1:
        by = by[0]
    whole = (*shape[:-1], size)
    fill = Pad(shape, whole, corner=True)
    fft = FFT(whole, axes=axes, centred=False)
    return [fill.H, fft.H, Diagonal(by, whole), fft, fill]


def _along_which(f: Multiply) -> list[int] | None:
    """The axes the real weights of a pattern do not vary along; None for no pattern."""
    found = _pattern(f)
    return found and [a for a in range(len(f.oshape)) if a not in found[1]]


def _convolved(op: LinearOperator, device: torch.device) -> LinearOperator | None:
    """The normal operator of Cartesian lines that are sampled off the grid along the
    readout, on ramps, as one kernel: the step between the mask and its adjoint becomes
    a convolution, of the folded lines where the pattern is regular, else of the image
    with the pattern in the same function.  None where there is no such step or kernel.
    The rules are ReadoutConvolution, ConvolveFolded and OneConvolution in
    NormalRules.cpp.

    Without a lattice, 4 cores, 12 coils, on the grids of all coils and so, ms and MiB:
    32 x 432 x 496 719, 472 and 647, 52; 90 x 128 x 128 110, 113 and 67, 0;
    4 x 240 x 240 21, 61 and 17, 0.  An A40, ten products of conjugate gradients: 288,
    325 and 191, 209; 89, 73 and 45, 45; 12.2, 56 and 9.8, 7; but 5 x 136 x 156 7.2, 28
    and 8.3, 3."""
    given = list(op._factors())
    steps = [i for i, f in enumerate(given) if hasattr(f, "_on_shape")]
    if len(steps) != 1:
        return None
    (i,) = steps
    step, rest = given[i], [*given[:i], *given[i + 1 :]]
    runs, count = [], 0
    for f, of in _runs(rest):  # a step inside of a run goes in front of it: the rules
        if count <= i < count + len(of):  # say whether it may
            runs.append((step, [step]))
        runs.append((f, of))
        count += len(of)
    found = folded([f for f, _ in runs], _along_which)
    if found is None or not any(
        type(f) is tuple and f[1] == "convolved" for f in found
    ):
        return None
    stands = {id(f): of for f, of in runs}
    some = _made([g for f in found for g in stands.get(id(f), [f])], device)
    if some is None:
        return None
    kept = {id(f) for f in given}
    new = [k for k, f in enumerate(some) if id(f) not in kept]
    first, last = new[0], new[-1]
    if new != list(range(first, last + 1)) or not 0 < first <= last < len(some) - 1:
        return None
    made = some[first : last + 1]
    # The kernel is from maps to maps; a real part or a phase may be around it.
    core = [some[first - 1], *made, some[last + 1]]
    if not _runtime.line_kernel(_Compose(core, simple=True), device):
        return None
    fill = next(k for k, f in enumerate(made) if type(_plainly(f)) is Pad)
    if patterns := [f for f, _ in runs if isinstance(f, _Regular)]:
        plain = [*made[:fill], *made[fill + 5 :]]
        if device.type != "cpu":  # a pass of its own, on the sums or the lines
            ffts = [f for f in plain if type(f) is FFT]
            if not _runtime.transforms(made[fill + 3].ishape[-1]):
                return None
            if ffts and not _runtime.transforms(ffts[0].ishape[ffts[0].axes[0]]):
                return None
        short = _Compose([*some[:first], *plain, *some[last + 1 :]])
        for pattern in patterns:
            take = _cost.shortened(device, pattern.together)
            if take is None:
                take = _in_one_pass(plain) and _quicker(short, _Compose(rest), device)
            if not take:
                return None
    # The tables where the pattern is.
    near = (as_given(_plainly(f)) for f in rest if _pattern(f) is not None)
    there = next(near, step._matrix).device
    if there.type != "cpu":
        some[first : last + 1] = _together(made, there)
    return _Compose(some, simple=True)


def _between_lists(op: LinearOperator, device: torch.device) -> LinearOperator | None:
    """``op`` with a step along the readout between a mask and its adjoint (the normal
    operator of an encoding on ramps) on a list of the acquired lines (``Sampled``) and
    not on the grids of all coils; None where there is none, or the lines are many or on
    no lattice."""
    out, steps = list(op._factors()), []
    for i in range(1, len(out) - 1):
        after, f, mask, F = (*out[i - 1 : i + 3], None)[:4]
        if not hasattr(f, "_on_shape"):
            continue
        if hasattr(mask, "on_lines"):  # an echo train with a field map
            A = mask.on_lines() if adjoint_pair(after, mask) else None
            if A is None or math.prod(A.oshape) > _FEW * math.prod(mask.oshape):
                continue
            out[i - 1 : i + 2] = [A.H, f._on_shape(A.oshape), A]
            return _Compose(out)
        if type(F) is not FFT:
            continue
        found, shape, first = _pattern(mask), f.ishape, F.axes[0]
        if found is None or hasattr(mask, "_live") or f.oshape != shape:
            continue
        if not (same(_plainly(after), _plainly(mask)) or adjoint_pair(after, mask)):
            continue
        lines = range(first, len(shape) - 1)
        if F.axes != (*lines, len(shape) - 1) or not set(found[1]) <= set(lines):
            continue
        w = found[0].reshape([n if a in found[1] else 1 for a, n in enumerate(shape)])
        w = w.expand(shape).select(-1, 0).reshape(-1, *shape[first:-1])[0]
        at = (w != 0).nonzero()
        if len(lines) > 2 or not 0 < len(at) <= _FEW * w.numel():
            continue
        some, there = w[tuple(at.T)], as_given(mask).device
        weights = None if bool((some == 1).all()) else some.to(there)
        S = Sampled(at.to(there), shape, len(lines) + 1, weights)
        out[i - 1 : i + 2] = [S.H, f._on_shape(S.oshape), S]
        steps.append(i)
    made, ends = [], [-1, *steps, len(out)]
    for a, b in zip(ends[:-1], ends[1:], strict=True):
        # Without short transforms a list is gathered from the grids of the coils.
        side = _shortened(_Compose(out[a + 1 : b]), device) if steps else None
        if side is None:
            return None
        made += [*side._factors(), *out[b : b + 1]]
    return _Compose(made)


def from_lines(
    op: LinearOperator, device
) -> tuple[LinearOperator, torch.Tensor] | None:
    """``op`` from the lines alone of its input that it does not multiply by zero,
    ``(*batch, lines, x)``, and which rows of the grid, all axes but the last in
    one, those are.  None where they are most of it, or where the grid would still be
    made of them: only short transforms read a list of lines as it is."""
    key = "from lines", device
    if key not in op._kept:
        with torch.device("cpu"):
            op._kept[key] = _from_lines(op, device)
    return op._kept[key]


def _from_lines(op, device) -> tuple[LinearOperator, torch.Tensor] | None:
    shape = op.ishape
    first = next((f for f in op._factors()[::-1] if not isinstance(f, Reshape)), None)
    if first is None or len(shape) < 2 or first.ishape[-1:] != shape[-1:]:
        return None
    if math.prod(first.ishape) != math.prod(shape):
        return None
    own = getattr(first, "from_lines", None)  # an echo train with a field map
    if own is not None:
        found = own()
        if found is None or len(found[1]) > _FEW * math.prod(shape[:-1]):
            return None
        factors = op._factors()
        rest = factors[: next(i for i, f in enumerate(factors) if f is first)]
        return (_Compose([*rest, found[0]]) if rest else found[0]), found[1]
    on = _used(first, True)
    if on is None:
        return None
    on = on.reshape(shape[:-1])
    if not 0 < int(on.sum()) <= _FEW * on.numel():
        return None
    for d in range(1, min(2, on.dim()) + 1):  # the grid's axes that lines are along
        one = on[(0,) * (on.dim() - d)]
        if not bool((on == one).all()):
            continue
        lines = Sampled(one.nonzero().to(device), shape, ndim=d + 1)
        few = op @ lines.H
        ran = stand_in(few, device)
        if ran is not few and not any(
            type(_plainly(f)) is Sampled for f in ran._factors()
        ):
            return few, on.reshape(-1).nonzero().reshape(-1)
    return None


def _together(factors: list, device, copy: bool = False) -> list:
    """The factors on ``device``.  Moved in one go: a table that two of them
    share stays one argument of the kernel, else its form is another."""
    return _Compose(factors).to(device, copy=copy)._factors()


def _in_one_pass(normal: list) -> bool:
    """Whether the card's one-pass kernel takes this normal, at its sizes."""
    inner = [f for f in normal if not isinstance(f, _Adjoint)]
    folds = [f for f in inner if type(f) is Fold][::-1]  # in the order applied
    ffts = [f for f in inner if type(f) is FFT]
    if not folds or len(folds) > 2 or len(ffts) > 1:
        return False
    along = ffts[0].axes[0] if ffts else folds[0].axis + folds[0].onto.shape[-1] - 1
    sets = folds[1].many if len(folds) == 2 else 1
    return _runtime.folds(sets, folds[0].many, folds[0].oshape[along], bool(ffts))


def _shortened(
    op: _Compose, device: torch.device, known: Callable | None = None
) -> LinearOperator | None:
    """The rules are ShortTransforms and SlicesTogether in NormalRules.cpp.  Here:
    which factors are regular patterns (``known``: ``_runs``) or slices excited
    together (``_with_bands``), and whether it pays."""
    factors = op._factors()
    runs = known(factors) if known else _listed_runs(factors)
    if any(getattr(f, "_native", False) for f, _ in runs or [(f, f) for f in factors]):
        return None  # runs in steps: each kernel among them is asked again
    runs = runs or _runs(factors)
    while not all(isinstance(f, LinearOperator) for f, _ in runs):
        given = {id(f): of for f, of in runs}  # what a factor stands for
        found = folded([f for f, _ in runs])
        if found is None:
            return None
        found = [g for f in found for g in given.get(id(f), [f])]
        sites = [f for f in found if type(f) is tuple and type(f[0]) is not tuple]
        used = list({id(f[0]): f[0] for f in sites}.values())
        where = {
            id(f[0] if type(f) is tuple else f): next(
                (g for g in of if type(g) is Sampled), of[0]
            )
            for f, of in runs
        }
        some = _made(found)
        # The tables where the pattern is.
        first = _plainly(where[id(used[0])])
        there = (first._table[0] if type(first) is Sampled else as_given(first)).device
        kept = {id(f) for f in factors}
        if there.type != "cpu":
            new = iter(_together([f for f in some if id(f) not in kept], there))
            some = [f if id(f) in kept else next(new) for f in some]
        made = _Compose(some)
        # Without its kernel it would run in pieces, a bank of coil images
        # between them.
        core = some[
            isinstance(some[0], Reshape) : len(some) - isinstance(some[-1], Reshape)
        ]
        if any(isinstance(f, Reshape) for f in core):  # weights behind the samples
            return None
        candidate = _Compose(core)
        if device.type == "cpu" and _runtime.jit_enabled():
            from . import _apply

            # Avoid compiling a single folded kernel across a planned cut.
            # Each part can still shorten its own regular transforms.
            if _apply.at_waists(op, device, torch.complex64) is not None and not (
                _apply._there(candidate, device, torch.complex64, allow_jit=False)
            ):
                return None
        plain, lines = _runtime.has_kernel(candidate, device)
        if not (_runtime.jit_enabled() or plain):
            return None
        one_pass = lines and _in_one_pass([f for f in some if id(f) not in kept])
        ways = {isinstance(f, _Adjoint) for f in some if type(_plainly(f)) is FFT}
        dear = []
        for r in used:
            take = _cost.shortened(device, r.together, len(ways) != 1)
            if take is None:
                take = one_pass and _quicker(made, op, device)
            if not take:
                dear.append(r)
        if not dear:
            made._short_why = used[0].why()
            return made
        again: list = []
        for f, of in runs:
            stays = any((f[0] if type(f) is tuple else f) is r for r in dear)
            again += [(g, [g]) for g in of] if stays else [(f, of)]
        runs = again
    return None


def _quicker(short: _Compose, whole: _Compose, device: torch.device) -> bool:
    """Whether the kernel of a fold is faster than the whole transforms by
    their best kernel, by the cost formula."""
    from . import _choices  # it imports the planner, which imports this module

    ways = ("plain", "lines")
    least = min(_choices.predicted(whole, way, device) for way in ways)
    return _choices.predicted(short, "lines", device) < least


def _plainly(f: LinearOperator) -> LinearOperator:
    return f.op if isinstance(f, _Adjoint) else f


def _runs(factors: list) -> list[tuple]:
    """The factors with each run of patterns that together lie on a lattice as
    one, beside the factors it is."""
    if all(map(_dense, factors)):
        return [(f, [f]) for f in factors]
    out: list[tuple] = []
    beside = {_whole(_plainly(f)) for f in factors}
    i = 0
    while i < len(factors):
        j = i
        while True in beside and j < len(factors) and _pattern(factors[j]) is not None:
            j += 1
        found = regular(factors[i:j]) if j > i else None
        if found is None:
            j = i + 1
            out.append((factors[i], factors[i:j]))
        else:
            out.append((found, factors[i:j]))
        i = j
    return out


def _with_bands(factors: list) -> list[tuple]:
    """The factors with each matrix that is slices excited together, and stands
    behind their transform, as what is known of it, beside the factor it is."""
    out: list[tuple] = []
    seen: list[tuple[LinearOperator, _Bands]] = []
    taken: set[int] = set()
    plain = [_plainly(f) for f in factors]
    for i, f in enumerate(factors):
        adjoint = isinstance(f, _Adjoint)
        k = i - 1 if adjoint else i + 1
        found = None
        if (
            isinstance(plain[i], Mix)
            and 0 <= k < len(factors)
            and isinstance(factors[k], _Adjoint) == adjoint
        ):
            # An operator and its adjoint may have been made apart.
            same = (b for g, b in seen if _alike(g, plain[i]))
            found = next(same, None) or _bands(plain[i], plain[k])
        if found is None:
            out.append((f, [f]))
            continue
        seen.append((plain[i], found))
        of = [f]
        # The lines of the scan alone, one place in front of them left out.
        near = factors[i + 1 : i + 3] if adjoint else factors[max(i - 2, 0) : i]
        S = _lines_alone(near if adjoint else near[::-1], plain[i], adjoint)
        if S is not None:
            found, of = _ListedBands(found, S), [f, *near] if adjoint else [*near, f]
            for g in near:
                taken.add(id(g))
            if not adjoint:
                del out[-2:]
        out.append(((found, adjoint), of))
    return [run for run in out if id(run[1][0]) not in taken or len(run[1]) > 1]


def _lines_alone(near: list, M: Mix, adjoint: bool) -> Sampled | None:
    """The list of samples behind slices excited together, there being nothing but a
    reshape between them."""
    if len(near) != 2 or not isinstance(_plainly(near[0]), Reshape):
        return None
    S = near[1]
    if type(S) is not Sampled or S.basis is not None or hasattr(S, "_live"):
        return None
    batch, spatial = M.oshape[: M.axis], M.oshape[M.axis + 1 :]
    if S.adjoint != adjoint or S.d != 1 or (S.batch, S.spatial) != (batch, spatial):
        return None
    _, reached, _, order = S._table
    return S if len(reached) == len(order) else None


def convolved_forms(C: LinearOperator, ndim: int) -> list[LinearOperator]:
    """Those of ``forms`` that are normal operators and leave the readout alone, with a
    convolution along it (``_convolved``)."""
    made = []
    for op in forms(C, ndim):
        out = op._factors()
        folds = [k for k, f in enumerate(out) if type(f) is Fold]
        if op.ishape != op.oshape or not folds or not isinstance(out[1], _Adjoint):
            continue
        shape, n = out[folds[-1]].oshape, op.ishape[-1]
        inner = out[1:-1]
        if any(type(f) is FFT and len(shape) - 1 in f.axes for f in inner):
            continue
        if any(
            f.axis + f.phases.dim() > len(shape) - 1
            for f in map(out.__getitem__, folds)
        ):
            continue
        fill = Pad(shape, (*shape[:-1], 2 * n), corner=True)
        fft = FFT(fill.oshape, axes=len(shape) - 1, centred=False)
        by = Diagonal(torch.ones(2 * n), fill.oshape)
        block = [fill.H, fft.H, by, fft, fill]
        made.append(
            _Compose([*out[: folds[-1]], *block, *out[folds[-1] :]], simple=True)
        )
    return made


def forms(C: LinearOperator, ndim: int) -> list[LinearOperator]:
    """Every product with short transforms behind the coil maps ``C`` of 2-D or
    3-D images, for the kernel catalog: one or two neighbouring axes, lines
    shifted against each other by whole places or by parts of one, weights
    alike along both axes, along the lines, or along neither."""
    rank = len(C.oshape)
    F = FFT(C.oshape, range(rank - ndim, rank))
    made = []

    def add(pattern, axes, both_ways=False):
        for w, at in ((pattern, axes), (pattern.T, axes[::-1]))[: 1 + both_ways]:
            short = _Regular(read(w), F.oshape, at)
            made.append([C.H, *_made(folded([F.H, short, F])), C])
            made.append([*_made(folded([short, F])), C])
            back = [C.H, *_made(folded([F.H, short]))]
            some = copy.copy(back[-1])  # samples given as a list, some not taken
            some.partial = True
            made.extend([back, [*back[:-1], some]])

    for a in range(rank - ndim, rank):
        n = C.oshape[a]
        for cut in (0, n // 2):
            pattern = torch.zeros(1, n)
            pattern[0, cut::2] = 1
            add(pattern, (None, a))
    for a in range(rank - ndim, rank - 1):
        n1, n2 = C.oshape[a : a + 2]
        i, j = torch.arange(n1)[:, None], torch.arange(n2)[None]
        for step in (0, 1):
            pattern = ((j % 2 == 0) & ((i - step * (j // 2)) % 2 == 0)).float()
            for w in (
                pattern,
                pattern * (j >= n2 // 2),
                pattern * (i >= n1 // 2),
                pattern * (i + j >= n2 // 2),
            ):
                add(w, (a, a + 1), both_ways=True)
    return [_Compose(f) for f in made]
