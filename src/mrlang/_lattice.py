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

import math
from dataclasses import dataclass

import torch

from . import _cost, _runtime
from ._linop import (
    FFT,
    Diagonal,
    Emitter,
    LinearOperator,
    Multiply,
    _Adjoint,
    _Compose,
    _tensor_type,
    adjoint_pair,
    as_given,
)


class Fold(LinearOperator):
    """Places that fall on each other added up, each with a phase: the grid
    axes from ``axis`` on become ``short`` ones.  ``onto`` has for every place
    of the long grid the place of the short one it falls on, ``(*long, k)``,
    negative where it falls on none; as many fall on one as on any other.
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
        many = order.numel() // falls
        if many * falls != order.numel() or not torch.equal(
            flat[order], torch.arange(falls).repeat_interleave(many)
        ):
            raise ValueError("not every place of the short grid gets as many")
        order = order.reshape(falls, many).T.reshape(many, *short)
        to = torch.stack(torch.unravel_index(order, long), -1)
        self.to_places = to.to(torch.int32).contiguous()
        self.onto = onto.to(torch.int32).contiguous()
        self.phases = phases.to(torch.complex64).contiguous()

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
        return e.emit(
            f"mri.fold {', '.join(names)} {{axis = {self.axis}}} : "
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


class _Short:
    """The factors of the short transform of one lattice, for
    the transform ``F`` whose grid is ``axes`` (the other, the lines):
    neighbours, in either order, or the lines alone."""

    def __init__(self, found: Lattice, F: FFT, axes: tuple[int | None, int]) -> None:
        self.found, self.shape, self.axes = found, F.oshape, axes
        #: The axes transformed as they were.
        self.others = tuple(a for a in F.axes if a not in axes)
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

    def other(self, shape, weights=None) -> Fold:
        """The other axis, after the transform along the lines: the phase of
        where each line starts, and optionally a weight for each line."""
        f = self.found
        (m1, m2), n1 = f.short, f.grid[0]
        j = torch.arange(m2)
        r1 = self.r[0][:, :1]
        cycles = (f.start + f.step * j - n1 // 2) * r1.double() / n1
        onto = ((r1 % m1).expand(n1, m2), j.expand(n1, m2))
        fold = self._fold(onto, cycles, f.spacing**-0.5, f.short, shape)
        if weights is not None:
            w = weights if self.axes[0] < self.axes[1] else weights[:, None]
            fold.phases = (fold.phases * w).contiguous()
        return fold

    def picked(self, shape) -> Fold:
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
            return Fold(onto[0, :, 1:], phases[0], (m2,), shape, a2)
        short = f.short
        if a1 > a2:
            onto, phases, short = onto.transpose(0, 1).flip(-1), phases.T, short[::-1]
        return Fold(onto.contiguous(), phases.contiguous(), short, shape, min(a1, a2))

    def normal(self) -> list[LinearOperator]:
        """``F^H W F`` with ``W`` the pattern's weights (not squared here),
        ``F`` the whole transform."""
        f, (a1, a2) = self.found, self.axes
        along1, along2 = f.varies
        w = f.weights
        if f.together and (f.step == 0 or not along1):
            B = self.both()
            axes = [a for a, v in ((a1, along1), (a2, along2)) if v]
            if not axes:
                return _around([B.H, B], w.flatten()[0])
            G = FFT(B.oshape, sorted(axes), centred=False)
            return [B.H, G.H, self._middle(B.oshape), G, B]
        Y = self.lines()
        Gy = FFT(Y.oshape, a2, centred=False)
        if not along1:
            Z = self.other(Y.oshape, w[0].sqrt())
            return [Y.H, Gy.H, Z.H, Z, Gy, Y]
        Z = self.other(Y.oshape)
        Gz = FFT(Z.oshape, a1, centred=False)
        return [Y.H, Gy.H, Z.H, Gz.H, self._middle(Z.oshape), Gz, Z, Gy, Y]

    def why(self) -> str:
        """The line ``plan()`` adds."""
        f = self.found
        moved = ", shifted from line to line" if f.step else ""
        return (
            f"a regular pattern, one line in {f.fold}{moved}: the places of the "
            "image that fall on each other are added before the transform"
        )

    def forward(self) -> list[LinearOperator]:
        """``W F``, onto the whole k-space with zeros between the samples."""
        f, (a1, a2) = self.found, self.axes
        if f.together and f.step == 0:
            B = self.both()
            axes = [a for a in (a1, a2) if a is not None]
            some = [FFT(B.oshape, sorted(axes), centred=False), B]
        else:
            Y = self.lines()
            Z = self.other(Y.oshape)
            some = [
                FFT(Z.oshape, a1, centred=False),
                Z,
                FFT(Y.oshape, a2, centred=False),
                Y,
            ]
        for a in self.others:  # neighbours together, as the kernels are
            if a - 1 not in self.others:
                run = [a]
                while run[-1] + 1 in self.others:
                    run.append(run[-1] + 1)
                some.insert(0, FFT(some[0].oshape, run))
        return [self.picked(self.shape).H, *some]

    def _middle(self, shape) -> Diagonal:
        """The weights on the short grid, over its axes and those after."""
        a1, a2 = self.axes
        w, first = self.found.weights, a2
        if a1 is None:
            w = w[0]
        else:
            w, first = (w, a1) if a1 < a2 else (w.T, a2)
        behind = len(shape) - first - w.dim()
        return Diagonal(w.reshape(*w.shape, *(1,) * behind), shape)


def _around(factors: list[LinearOperator], number) -> list[LinearOperator]:
    from ._algebra import _Scale

    number = float(number)
    if number == 1:
        return factors
    return [_Scale(number, factors[0].oshape), *factors]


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


def short_of(patterns: list[LinearOperator], F: FFT) -> _Short | None:
    """The lattice of the product of pointwise factors, of the readings along
    either axis the one that transforms least."""
    whole, axes = None, None
    for found in map(_pattern, patterns):
        if found is None or (axes is not None and found[1] != axes):
            return None
        whole, axes = found[0] if whole is None else whole * found[0], found[1]
    if not set(axes) <= set(F.axes) or not _whole(F):
        return None
    if len(axes) == 1:
        got = read(whole[None])
        return None if got is None else _Short(got, F, (None, axes[0]))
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
            best, least = _Short(got, F, at), key
    return best


def stand_in(op: LinearOperator, device: torch.device, dtype=torch.complex64):
    """What runs in place of ``op`` on ``device``: the same product with short
    transforms where a regular pattern allows them, else ``op``."""
    if type(op) is not _Compose or dtype != torch.complex64:
        return op
    if _cost.shortened(device) is False or getattr(op, "_in_lines", False):
        return op
    key = "short", device
    if key not in op._kept:
        from . import _layout  # made on top of this module

        with torch.device("cpu"):  # patterns are read there, whatever the default
            made = _layout.shortened(op, device) or _shortened(op, device)
        op._kept[key] = made
    return op._kept[key] or op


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


def _shortened(op: _Compose, device: torch.device) -> LinearOperator | None:
    factors = op._factors()
    if any(getattr(f, "_native", False) for f in factors):
        return None  # runs in steps: each kernel among them is asked again
    if all(map(_dense, factors)):
        return None
    for found in (*_normals(factors), *_products(factors)):
        i, j, patterns, F, turned = found
        short = short_of(patterns, F)
        if short is None:
            continue
        some = short.forward() if j - i == 2 else short.normal()
        # The tables where the pattern is.
        plain = patterns[0].op if isinstance(patterns[0], _Adjoint) else patterns[0]
        there = plain.weights.device
        if there.type != "cpu":
            some = _together(some, there)
        if turned:
            some = [f.H for f in reversed(some)]
        made = _Compose([*factors[:i], *some, *factors[j:]])
        # Without its kernel it would run in pieces, a bank of coil images
        # between them.
        plain, lines = _runtime.has_kernel(made, device)
        if not (_runtime.jit_enabled() or plain):
            return None
        take = _cost.shortened(device, short.found.together)
        if take is None:
            take = lines and _in_one_pass(some) and _quicker(made, op, device)
        if not take:
            continue
        made._short_why = short.why()
        return made
    return None


def _quicker(short: _Compose, whole: _Compose, device: torch.device) -> bool:
    """Whether the kernel of a fold is faster than the whole transforms by
    their best kernel, by the cost formula."""
    from . import _choices  # it imports the planner, which imports this module

    ways = ("plain", "lines")
    least = min(_choices.predicted(whole, way, device) for way in ways)
    return _choices.predicted(short, "lines", device) < least


def _normals(factors: list):
    """``F.H @ patterns @ F``: where it starts and ends, the patterns and ``F``,
    and that it is not read the other way round."""
    for j, F in enumerate(factors):
        if not _whole(F):
            continue
        i = j - 1
        while i >= 0 and _pattern(factors[i]) is not None:
            i -= 1
        if 0 <= i < j - 1 and adjoint_pair(factors[i], F):
            yield i, j + 1, factors[i + 1 : j], F, False


def _products(factors: list):
    """``pattern @ F``, or its adjoint, in the same words."""
    for i, (a, b) in enumerate(zip(factors, factors[1:], strict=False)):
        if _whole(b) and _pattern(a) is not None:
            yield i, i + 2, [a], b, False
        elif isinstance(a, _Adjoint) and _whole(a.op) and _pattern(b) is not None:
            yield i, i + 2, [b], a.op, True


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
            short = _Short(read(w), F, at)
            made.append([C.H, *short.normal(), C])
            made.append([*short.forward(), C])
            made.append([C.H, *(f.H for f in reversed(short.forward()))])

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
