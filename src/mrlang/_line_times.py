"""Off-resonance in echo-planar imaging: every phase-encode line has its own time.

The image at line ``j`` is ``x exp(2 pi i f t_j)``.  Along the readout and across the
partitions (or the slices excited together) the encoding is what it was, so for a
coil and a place along the readout

    s[z, j] = sum_y exp(2 pi i f[z, y] t_j) exp(-2 pi i k_j y / n) m[z, y] x[z, y]

is one small matrix, lines by phase encodes, the same for all coils.  It is applied
exactly, without time segments and their error, in one of three ways:

- the echoes of a shot follow each other evenly, as they nearly always do: one compiled
  kernel makes the matrix as it goes (``_Train``), by its sums on a card and by a
  transform along the train on a processor;
- else, on a processor, from two tables where blocks of lines are alike (``_Tables``);
- else by the matrix products of PyTorch.

In ``A^H A`` the transforms along the readout cancel, so a solve on a processor does all
its iterations for a few places along it, and then for the next (``_places``): nothing
is held for the whole volume.

``A^H A``, 12 coils, 4 cores, ms by a train and by tables: 4 x 240 x 240 with 70 lines 4
and 48, 32 x 432 x 496 with 82 lines 100 to 130 and 980 to 1200.  Time segments of whole
transforms took 746 ms at 5 x 136 x 156.
"""

from __future__ import annotations

import math

import torch

from . import _runtime
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Matrices,
    Mix,
    Multiply,
    RealPairs,
    _once,
    as_given,
)

#: Bytes of the matrices and maps of the places at hand, unless ``LEAST`` are more.
#: 4 cores, ms and MiB of 10 iterations: 5 x 136 x 156 with 8, 16 and 78 places 106
#: and 9, 127 and 16, 121 and 68; 4 x 240 x 240 with 4, 8, 16 and 40 397 and 9, 324
#: and 15, 284 and 26, 246 and 60; 40 x 270 x 310 with 1, 2, 4 and 8 4620 and 67, 4076
#: and 82, 3529 and 112, 3807 and 172.
TOGETHER = {"cpu": 8 << 20, "cuda": 256 << 20}
LEAST = 4
#: Places along the readout for which the tables are made at once: a register's worth,
#: or two of them for a few slices; and as many partitions as make ``FEW``
#: phase encodes.  Fewer are worked on by one thread, more leave the cache: 4 cores, ms
#: for 2048, 4096, 8192 and all, 90 x 128 x 128 205, 176, 185, 191; 32 x 432 x 496 914,
#: 744, 822, 850.
PLACES, FEW = 16, 1 << 12


def _matrices(field: torch.Tensor, times: torch.Tensor, lines: torch.Tensor):
    """``(.., phase encodes, lines)``, for the field ``(.., phase encodes)``
    in Hz."""
    n = field.shape[-1]
    y = torch.arange(n, device=field.device) - n // 2
    turns = (y[:, None] * (lines - n // 2)) % n / -n  # without the whole turns
    angle = (field[..., None] * times).add_(turns)
    angle.mul_(2 * math.pi)
    size = n**-0.5  # torch.polar is 7 times slower than a cosine and a sine
    return torch.complex(angle.cos().mul_(size), angle.sin().mul_(size))


def _goes_on(times: torch.Tensor, lines: torch.Tensor, p: int) -> bool:
    """Whether the lines and their times go on after ``p`` lines as they began, but for
    one shift."""
    times, lines = times.to("cpu", torch.float64)[: len(lines)], lines.cpu()
    moved, later = lines[p:] - lines[:-p], times[p:] - times[:-p]
    near = 1e-7 * float(times.abs().max())
    return bool((moved == moved[0]).all() and ((later - later[0]).abs() <= near).all())


def _blocks(times: torch.Tensor, lines: torch.Tensor) -> tuple[int, int] | None:
    """``(lines in a block, blocks)`` where the lines and their times go on in every
    block as in the first, but for a shift: the entry of a matrix is then one of a
    line in its block times one of the block.  A few lines beyond the last are part of
    the last block.  The sizes are those a processor sums in registers."""
    best = None
    for p in (8, 12, 16):
        many = -(-len(lines) // p)
        if many < 2:
            break
        if _goes_on(times, lines, p):
            work = many * (p + 1.5)  # the maps are read once for every block
            best = min(best or (work, p, many), (work, p, many))
    return best and best[1:]


def _period(times: torch.Tensor, lines: torch.Tensor) -> int | None:
    """After how many lines, 8 or a few more, the lines and their times go on as they
    began, but for one shift: with one shot always, with ``s`` after a multiple."""
    for p in range(8, 17):
        if len(lines) < 2 * p:
            return None
        if _goes_on(times, lines, p):
            return p
    return None


#: Half of the lines in a run of ``Echoes``, and the runs that a block of a card holds.
HALF, RUNS = 4, 48
#: The lines of a shot that a processor's kernel has a grid for (common/echoes.h).
LONGEST = 890
#: How a processor applies ``A^H A``, by name, for comparisons: "train" (``_Train``) or
#: "tables" (``_Tables``); None as is thought best.
WAY = None


def _train(times, lines, kz, size, around: int, ny: int, whole: bool = False):
    """``(runs, weights, steps, slots, kz)`` for ``Echoes``, of lines ``lines`` at
    ``times`` and ``kz``, known but for multiples of ``around``, with weights ``size``.
    ``slots`` are the places of the lines among those of all runs, ``kz`` is what the
    runs take it for there.  A run has ``2 HALF`` lines, or is a ``whole`` shot.  None
    where the echoes of a shot do not follow each other evenly."""
    near = 1e-7 * float(times.abs().max())

    def mean(v):
        """Of numbers that are the same but for multiples of ``around``."""
        off = v - v[0]
        return float(v[0] + (off - around * (off / around).round()).mean())

    for shots in range(1, min(16, len(lines) - 1) + 1):
        a, b, c = (v[shots:] - v[:-shots] for v in (lines, times, kz))
        turns = (c - c[0]) / around
        off = float((turns - turns.round()).abs().max())
        if bool((a == a[0]).all()) and float((b - b[0]).abs().max()) <= near:
            if off < 1e-5:
                break
    else:
        return None
    # The mean step: one difference is off by the rounding of two times, which counts
    # as often as there are lines to the end of a run.
    line, time, part = float(a[0]), float(b.mean()), mean(c)
    long = -(-len(lines) // shots) if whole else 2 * HALF
    runs, weights, odd = [], [], long - 1
    slots, taken = torch.empty(len(lines), dtype=torch.long), kz.clone()
    for shot in range(shots):
        for i in range(shot, len(lines), long * shots):
            some = size[i::shots][:long]
            first = long * len(runs)
            along = torch.arange(len(some))
            slots[i::shots][:long] = first + along
            begin = mean(kz[i::shots][:long] - part * along)
            taken[i::shots][:long] = begin + part * along
            weights.append(torch.nn.functional.pad(some, (0, long - len(some))))
            middle = (times[i::shots][:long] - time * along).mean() + odd / 2 * time
            ky, z = 2 * (float(lines[i]) - ny // 2) + odd * line, 2 * begin
            runs.append((float(middle), ky, z + odd * part))
    if len(runs) > RUNS or (whole and long > LONGEST):
        return None
    steps = torch.tensor([time / 2, line, part])
    return torch.tensor(runs), torch.stack(weights).float(), steps, slots, taken


def _shared(parts: int) -> int:
    """How many registers of places at a time give every thread as much to do, or
    nearly, where each comes in so many parts."""
    threads = torch.get_num_threads()
    return next(
        n
        for n in range(1, threads + 1)
        if parts * n / threads >= 0.9 * -(-parts * n // threads)
    )


class Lines:
    """What every direction needs: the maps ``(coils, z, y, x)``, the field ``(z, y,
    x)``, the lines that were sampled and their times, and ``weights`` ``(z, lines)``:
    a mask over the partitions, or, for slices excited together (``added``), what
    each is multiplied by in their sum."""

    def __init__(
        self, maps, field, times, lines, weights, added: bool, live=None
    ) -> None:
        self.maps, self.field, self.times = maps, field, times
        self.live = live  # the maps as they were given, where they are learned
        self.lines, self.weights, self.added = lines, weights, added
        self.coils, self.nz, self.ny, self.nx = maps.shape
        self.device = maps.device
        self.folded = None if added else self._regular()
        self.period = _period(times, lines)
        self.blocks = _blocks(times, lines) if self.device.type == "cpu" else None
        self._compiled = self._normal = None
        self.folds = 1 if self.folded is None else self.nz // self.folded[0]
        if self.blocks is not None:
            # (blocks, partitions that fall on each other, which, lines, 1), and none
            # for lines beyond the last.
            size, many = self.blocks
            w = self.weights if self.folded is None else self.folded[1]
            w = torch.nn.functional.pad(w, (0, size * many - len(lines)))
            w = w.view(self.folds, -1, many, size).permute(2, 0, 1, 3)
            self.by_block = w[..., None].contiguous()
        one = 8 * self.nz * self.ny * (len(lines) + 2 * self.coils)
        some = TOGETHER.get(self.device.type, 1 << 28) // one
        self.at_once = min(self.nx, max(LEAST, some))

    def one_coil(self) -> LineTimes:
        """The encoding of one coil whose map is one everywhere."""
        ones = torch.ones_like(self.maps[:1])
        given = self.field, self.times, self.lines, self.weights, self.added
        parts = 1 if self.added else self.nz
        image, samples = (self.nz, self.ny, self.nx), (1, parts, self.ny, self.nx)
        return LineTimes(Lines(ones, *given), image, samples)

    def _regular(self):
        """The partitions that fall on each other, where the mask is a lattice alike
        along them: how many are left, and the phases ``(z, lines)``."""
        w = self.weights.to("cpu", torch.float64)
        on, size = w != 0, w.amax(0)
        count, first = int(on[:, 0].sum()), on.int().argmax(0)
        z = torch.arange(self.nz)[:, None]
        if count == 0 or self.nz % count:
            return None
        spacing = self.nz // count
        if not torch.equal(w, ((z - first) % spacing == 0) * size):
            return None
        turns = (first - self.nz // 2) * (z - self.nz // 2) / self.nz
        size = (size * spacing**-0.5).expand(turns.shape)
        phases = torch.polar(size, -2 * math.pi * turns.double())
        return count, phases.to(self.device, torch.complex64)

    def in_one(self) -> _Train | None:
        """``A``, ``A^H`` and ``A^H A`` as one kernel each, where the lines are an echo
        train and the kernels are installed."""
        if self._normal is None:
            tables = self.device.type == "cpu" and WAY == "tables"
            self._normal = (None if tables else self._as_train(),)
        return self._normal[0]

    def _as_train(self, whole: bool | None = None) -> _Train | None:
        """``whole``: in whole shots, as a processor's kernels take them, or in runs."""
        if whole is None:
            whole = self.device.type == "cpu"
        w = self.weights.cpu().to(torch.complex128)
        size, folds = w.abs().amax(0), self.nz
        if self.added:
            if float((w.abs() - size).abs().max()) > 1e-5 * float(size.max()):
                return None
            # Slices excited together: a phase that goes on evenly from one to the next.
            z = torch.arange(self.nz)[:, None] - self.nz // 2
            turn = 2 * math.pi / self.nz

            def even(kz):
                along = -turn * z * kz
                return w[self.nz // 2] * torch.polar(torch.ones_like(along), along)

            kz = torch.zeros(w.shape[1], dtype=torch.float64)
            if self.nz > 1:  # from two slices, and then from what all are off by
                kz = -(w[1] * w[0].conj()).angle() / turn
                off = (w * even(kz).conj()).angle()
                off = off - off.mean(0)
                kz = (
                    kz
                    - (z * off).sum(0) / (z - z.double().mean()).square().sum() / turn
                )
            if float((even(kz) - w).abs().max()) > 1e-5 * float(size.max()):
                return None
        elif self.folded is None:
            return None
        else:
            folds = self.folds
            kz = (w != 0).int().argmax(0).double() - self.nz // 2
            size = size * folds**-0.5
        times, lines = self.times.cpu().double(), self.lines.cpu().double()
        each = size * self.ny**-0.5
        made = _train(times, lines, kz, each, folds, self.ny, whole)
        if made is None:
            return None
        *made, slots, kz = (v.to(self.device) for v in made)
        made = _Train(self, made, folds, slots, whole)
        if self.added:
            turn = w[self.nz // 2]
            made.turn = (turn / size).to(torch.complex64)[None, :, None].to(self.device)
        else:
            made.partitions = kz.round().long() + self.nz // 2
        ways = made.normal, made.there, made.back
        if _runtime.jit_enabled() or all(
            _runtime.has_kernel(A, self.device)[0] for A in ways
        ):
            return made
        return None

    def compiled(self) -> bool:
        """Whether the kernels of ``_Tables`` are installed, or may be made here."""
        if self._compiled is None:
            E = _Tables(self, 1, 1).E
            self._compiled = _runtime.jit_enabled() or all(
                _runtime.has_kernel(A, self.device)[0] for A in (E, E.H)
            )
        return self._compiled

    def pieces(self):
        """For ``_Tables``: partitions of a fold and places at a time, and where all of
        that size start."""
        alike = self.nz // self.folds
        few = alike
        if self.folded is not None:
            few = min(alike, max(1, FEW // (self.folds * self.ny)))
        long = PLACES * (1 + (self.folds * few * self.ny < FEW // 4))
        long = min(long, self.nx)

        def cuts(n, k):
            """``n`` in pieces of ``k``, and what is left over as a piece of its own."""
            whole = n - n % k
            yield k, range(0, whole, k)
            if whole < n:
                yield n - whole, (whole,)

        for a, firsts in cuts(alike, few):
            for b, ats in cuts(self.nx, long):
                yield a, b, [(first, at) for first in firsts for at in ats]

    def places(self):
        """Where each few places start, and how many they are."""
        for at in range(0, self.nx, self.at_once):
            yield at, min(self.at_once, self.nx - at)

    def room(self, places: int, device) -> tuple:
        """Arrays for the maps and the matrices of so many places."""
        shapes = (self.coils, self.ny), (self.ny, len(self.lines))
        return tuple(
            torch.empty((places, self.nz, *s), dtype=torch.complex64, device=device)
            for s in shapes
        )

    def matrices(self, at: int, count: int, out=None) -> torch.Tensor:
        """Of a few places: ``(places, z, y, lines)``."""
        field = self.field.narrow(-1, at, count).permute(2, 0, 1).contiguous()
        many = len(self.lines)
        if out is None:
            out = torch.empty((*field.shape, many), dtype=torch.complex64)
            out = out.to(self.device)
        if self.period is None:
            return out.copy_(_matrices(field, self.times, self.lines))
        # Those of a period, and then as many again by one factor a row, a
        # multiplication for a sine and a cosine.
        done = self.period
        out[..., :done] = _matrices(field, self.times[:done], self.lines[:done])
        while done < many:
            more = min(done, many - done)
            time = self.times[done] - self.times[0]
            line = self.lines[done] - self.lines[0] + self.ny // 2
            by = _matrices(field, time[None], line[None]).mul_(self.ny**0.5)
            torch.mul(out[..., :more], by, out=out[..., done : done + more])
            done += more
        return out

    def bring(self, at: int, room: torch.Tensor) -> torch.Tensor:
        """The maps of the places from ``at`` on, ``(places, z, coils, y)``."""
        some = self.maps.narrow(-1, at, room.shape[0])
        for c, m in enumerate(some):
            room[:, :, c].copy_(m.permute(2, 0, 1))
        return room

    def there_and_back(self, v: torch.Tensor) -> torch.Tensor:
        """``v`` ``(places, z, coils, lines)`` of every partition to the samples, times
        the squared mask, and back."""
        if self.added:
            w = self.weights[:, None]
            return (v * w).sum(1, keepdim=True) * w.conj()
        if self.folded is None:
            F = FFT(tuple(v.shape), axes=(1,))
            K = Diagonal(self.weights.square()[:, None], tuple(v.shape))
            return F.H(K(F(v)))
        count, phases = self.folded
        phases = phases[:, None]
        v = (v * phases).unflatten(1, (self.nz // count, count))
        return v.sum(1, keepdim=True).expand_as(v).flatten(1, 2) * phases.conj()


class _Maps(Coils):
    """Maps that every block reads as they lie, one partition or place too: they are
    written over between two calls."""

    _shared = (1,)


def by_tables(one, maps, block) -> LinearOperator:
    """``(coils, blocks, z, lines of a block, x)`` from an image ``(z, y, x)``, for the
    arrays of ``_Tables``: one kernel (tools/build_kernels.py)."""
    shape = (len(maps), *block.shape)
    E = Matrices(one, shape, axis=3, over=1) @ _Maps(maps, shape[1:])
    return E @ Multiply(block, shape[2:])


class Echoes(LinearOperator):
    """The lines of an echo train for every coil and place along the readout, from the
    phase of each voxel as it goes on from line to line (``mri.echoes``):
    ``(coils, z, y, x)`` to ``(coils, z that are left, runs, lines of a run, x)``.
    ``whole``: a run is a whole shot, as a processor takes them."""

    def __init__(
        self, field, runs, weights, steps, folds: int, coils: int, whole: bool = False
    ) -> None:
        # A kernel reads them as they lie: a map alike in all slices has to be there
        # for each.
        self.given = tuple(t.contiguous() for t in (field, runs, weights, steps))
        self.whole = whole
        self.folds = folds
        nz, ny, nx = field.shape
        self.ishape = coils, nz, ny, nx
        self.oshape = coils, nz // folds, *weights.shape, nx

    def _emit(self, e) -> str:
        size = "?" if self.whole else self.given[2].shape[1]
        types = "?x?x?", "?x3", f"?x{size}", "3"
        types = [f"tensor<{t}xf32>" for t in types]
        names = [e.weight(w, t) for w, t in zip(self.given, types, strict=True)]
        return e.emit(
            f"mri.echoes {', '.join(names)}, {e.size(self.folds)} : "
            f"{', '.join(types)} as {self.type}"
        )


def echoes_normal(
    maps, field, runs, weights, steps, folds: int, whole: bool = False
) -> LinearOperator:
    """``A^H A`` by ``Echoes``: one launch on a card (LowerEchoes.cpp), and one pass
    over the image on a processor, with ``whole`` shots (LowerTrains.cpp)."""
    E = Echoes(field, runs, weights, steps, folds, len(maps), whole)
    C = Coils(maps, field.shape)
    return C.H @ E.H @ E @ C


class _Train:
    """An encoding whose lines are an echo train, by ``Echoes``.  Its kernels leave the
    transform along the readout and the partitions that do not fall on each other."""

    turn = partitions = None

    def __init__(
        self, own: Lines, given, folds: int, slots: torch.Tensor, whole: bool
    ) -> None:
        self.folds, self.slots, self.count = folds, slots, own.nz // folds
        self.given, self.whole = given, whole
        self.normal = echoes_normal(own.maps, own.field, *given, folds, self.whole)
        back, turned, E, C = self.normal._factors()
        self.there, self.back = E @ C, back @ turned
        for A in (self.normal, self.there, self.back):
            A._whole = (
                True  # a kernel walks the coils itself, with none of their volumes
            )
        self.lines, self.ny = own.lines, own.ny
        shape = self.count, len(slots), own.nx
        self.F = FFT(shape, axes=(2,))
        if self.count > 1:
            self.F = FFT(shape, axes=(0,)) @ self.F
            # The transform is centred, and the partitions are counted from the middle
            # of all: a phase for each.
            k = torch.arange(self.count, dtype=torch.float64) - self.count // 2
            off = own.nz // 2 - self.count // 2
            turns = 2 * math.pi * k * off / self.count
            phase = torch.polar(torch.ones_like(k), turns).to(torch.complex64)
            self.phase = phase[:, None, None].to(own.device)
            self.k = k.long().to(own.device) % self.count

    def _at(self) -> tuple:
        """Partition and line, in the samples of a coil, of what the transform gives."""
        if self.partitions is None:
            return slice(None), self.lines
        k = self.k[:, None] if self.count > 1 else 0
        z = (self.partitions[None] + self.folds * k) % (self.folds * self.count)
        return z, self.lines

    def to_samples(self, x: torch.Tensor, got: torch.Tensor, place=None) -> None:
        """The samples of an image, into those of all lines; ``place``: of the acquired
        lines alone, as ``rows`` has them."""
        from ._apply import _run

        at = self._at() if place is None else place
        for coil, into in zip(_run(self.there, x.contiguous()), got, strict=True):
            some = coil.flatten(1, 2)[:, self.slots]
            some = self.F(some)
            if self.count > 1:
                some.mul_(self.phase)
            into[at] = some if self.turn is None else some * self.turn

    def rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The acquired lines of a coil among those of its grid, in order, and where in
        that list what the transform gives has its own: ``place`` of the other two."""
        z, line = self._at()
        rows = line if self.partitions is None else z * self.ny + line
        rows, place = rows.view(self.count, -1).flatten().sort()
        return rows, torch.argsort(place).view(self.count, -1)

    def to_image(self, x: torch.Tensor, got: torch.Tensor, place=None) -> None:
        """What the adjoint makes of samples, to an image; ``place``: of the acquired
        lines alone, as ``rows`` has them."""
        from ._apply import _run

        at = self._at() if place is None else place
        v = x.new_zeros(self.back.ishape)
        for coil, into in zip(x, v, strict=True):
            some = coil[at]
            if self.turn is not None:
                some = some * self.turn.conj()
            if self.count > 1:
                some = some * self.phase.conj()
            some = self.F.H(some)
            into.view(self.count, -1, x.shape[-1])[:, self.slots] = some
        got.copy_(_run(self.back, v))


class _Tables:
    """``A^H A`` for a few places along the readout, with the matrices as products of
    two small tables, which the compiled kernels multiply as they sum: they are never
    written out, and nothing is in another order than the image.

    ``y[c, b, z, j, x] = sum_y one[z, j, y, x] block[b, z, y, x] maps[c, z, y, x]
    image[z, y, x]`` for line ``j`` of block ``b``, and ``z`` a few of the partitions
    that a lattice adds up, or all where it adds none."""

    def __init__(self, own: Lines, places: int, few: int) -> None:
        self.own, self.few = own, few
        size, many = self.size, self.many = own.blocks
        #: Lines of a block after which they go on as they began, one with one shot.
        self.shots = next(
            (p for p in range(1, size) if _goes_on(own.times, own.lines[:size], p)),
            size,
        )
        folds = own.folds
        volume = folds * few, own.ny, places
        new = {"dtype": torch.complex64, "device": own.device}
        self.maps = torch.empty((own.coils, 1, *volume), **new)
        self.block = torch.empty((many, *volume), **new)
        self.one = torch.empty((volume[0], size, own.ny, places), **new)
        self.E = by_tables(self.one, self.maps, self.block)
        self.back = self.E.H

    def pick(self, a: torch.Tensor, first: int, at: int) -> torch.Tensor:
        """Of an array ``(.., z, y, x)`` what is worked on, ``z`` as two axes."""
        a = a.unflatten(-3, (self.own.folds, -1)).narrow(-3, first, self.few)
        return a.narrow(-1, at, self.one.shape[-1])

    def bring(self, first: int, at: int) -> None:
        """The maps and the tables of the partitions from ``first`` of a fold on, and
        of the places from ``at`` on."""
        own = self.own
        some = self.pick(own.maps, first, at)
        self.maps.view(some.shape).copy_(some)
        field = self.pick(own.field, first, at).flatten(0, 1)
        times, lines, size = own.times, own.lines, self.size

        def turn(time, line):
            """``exp(2 pi i (f time - line y / n))``."""
            n = own.ny
            y = torch.arange(n, device=field.device) - n // 2
            whole = ((y * line) % n / -n)[:, None]
            angle = (field * time).add_(whole).mul_(2 * math.pi)
            return torch.complex(angle.cos(), angle.sin())  # polar: 7 times slower

        def grow(table, count, each, done=1):
            """The rest of a table from its first ``done`` entries: twice as many at a
            time, by one factor, a multiplication for a sine and a cosine."""
            while done < count:
                more, k = min(done, count - done), done * each
                step = turn(times[k] - times[0], lines[k] - lines[0])
                torch.mul(table[:more], step, out=table[done : done + more])
                done += more

        one = self.one.transpose(0, 1)
        for j in range(self.shots):
            at = turn(times[j], lines[j] - own.ny // 2)
            torch.mul(at, own.ny**-0.5, out=one[j])
        grow(one, size, 1, self.shots)
        self.block[0].fill_(1)
        grow(self.block, self.many, size)

    def __call__(self, x: torch.Tensor, first: int) -> torch.Tensor:
        v = self.E(x)
        own = self.own
        w = own.by_block.narrow(2, first, self.few)
        if own.folded is None and not own.added:
            F, w = FFT(tuple(v.shape), axes=(2,)), w.flatten(1, 2)
            return self.back(F.H(F(v).mul_(w.square())))
        # (coils, blocks, partitions that fall on each other, which, lines, places)
        apart = v.unflatten(2, (own.folds, self.few))
        across = 3 if own.added else 2
        one = apart.mul_(w).sum(across, keepdim=True)
        torch.mul(one, w.conj(), out=apart)
        return self.back(v)


def _to_lines(maps, G, x):
    """``(places, z, y)`` to ``(places, z, coils, lines)``."""
    seen = (maps * x[:, :, None]).flatten(0, 1)
    return torch.bmm(seen, G.flatten(0, 1)).view(*maps.shape[:3], -1)


def _from_lines(maps, G, v):
    """The adjoint of ``_to_lines``; ``v`` is written over."""
    return _coil_images(G, v).mul_(maps).sum(2).conj_physical_()


def _coil_images(G, v):
    """The conjugate of what the lines ``v`` give for every coil, ``(places, z, coils,
    y)``; ``v`` is written over."""
    # conj(conj(v) G^T) is v G^H without a conjugate copy of G.
    seen = torch.bmm(v.conj_physical_().flatten(0, 1), G.flatten(0, 1).mT)
    return seen.view(*v.shape[:3], -1)


def _put(images, x, out, at) -> None:
    """``conj(x) images`` for the conjugates of coil images, added to what the maps
    ``out`` ``(coils, z, y, x)`` get at the places from ``at`` on."""
    some = images.mul_(x[:, :, None]).conj_physical_()
    for c, to in enumerate(out.narrow(-1, at, len(some))):
        to.add_(some[:, :, c].permute(1, 2, 0))


class _Live(torch.autograd.Function):
    """``op(x)``, an encoding with learned maps, its adjoint or its normal operator,
    with a gradient to the maps.

    What is recorded for a second derivative is the encoding of one coil with a map of
    ones, ``E``, and the maps as factors before it: slower, and holds the coil images.
    """

    @staticmethod
    def forward(ctx, x, maps, op):
        ctx.op = op
        ctx.save_for_backward(x, maps)
        ctx.save_for_forward(x, maps)
        return op._apply_native(x)

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None
        op, (x, maps) = ctx.op, ctx.saved_tensors
        dx = dm = None
        if ctx.needs_input_grad[0]:
            dx = _Live.apply(g, maps, op.H)
        if ctx.needs_input_grad[1]:
            if torch.is_grad_enabled():
                dm = _to_maps_recorded(op, x, g, maps)
            else:
                dm = op._to_maps(x, g).view(maps.shape)
        return dx, dm, None

    @staticmethod
    def jvp(ctx, dx, dm, _):
        op, (x, maps) = ctx.op, ctx.saved_tensors
        out = op._apply_native(dx) if dx is not None else 0
        return out if dm is None else out + _by_maps(op, x, dm, maps)


def _applied(op, x: torch.Tensor) -> torch.Tensor:
    maps = op.own.live
    if not torch._C._are_functorch_transforms_active():
        return _Live.apply(x, maps, op)
    # torch.func's transforms follow the steps one by one.
    E = op.own.one_coil()
    if isinstance(op, LineTimesNormal):
        return (maps.conj() * _for_each(E.N, maps * x).view(maps.shape)).sum(0)
    if op.adjoint:
        return (maps.conj() * _for_each(E.H, x).view(maps.shape)).sum(0)
    return _for_each(E, maps * x).view(op.oshape)


def _for_each(E, images) -> torch.Tensor:
    return torch.stack([E(v.reshape(E.ishape)).reshape(E.oshape) for v in images])


def _to_maps_recorded(op, x, g, maps) -> torch.Tensor:
    E = op.own.one_coil()
    if isinstance(op, LineTimesNormal):
        one, two = (_for_each(E.N, maps * v) for v in (g, x))
        dm = x.conj() * one + g.conj() * two
    else:
        image, samples = (g, x) if op.adjoint else (x, g)
        dm = image.conj() * _for_each(E.H, samples)
    return dm.view(maps.shape)


def _by_maps(op, x, dm, maps) -> torch.Tensor:
    """The change of ``op(x)`` with the maps' change ``dm``."""
    E = op.own.one_coil()
    if isinstance(op, LineTimesNormal):
        one = maps.conj() * _for_each(E.N, dm * x).view(maps.shape)
        two = dm.conj() * _for_each(E.N, maps * x).view(maps.shape)
        return (one + two).sum(0)
    if op.adjoint:
        return (dm.conj() * _for_each(E.H, x).view(maps.shape)).sum(0)
    return _for_each(E, dm * x).view(op.oshape)


class LineTimes(LinearOperator):
    """The encoding: an image ``(z, y, x)`` to ``oshape``, the samples of every coil."""

    _native = True
    toeplitz = True

    def __init__(self, own: Lines, ishape, oshape) -> None:
        self.own, self.adjoint = own, False
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)
        if own.live is not None:
            self._live = own.live

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        return _applied(self, x)

    def _to_maps(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """What the maps get: the coil images of the samples, times the conjugate of
        the image, whichever of the two came in."""
        image, samples = (g, x) if self.adjoint else (x, g)
        back = self if self.adjoint else self.H
        out = torch.zeros_like(self.own.maps)
        back._apply_native(samples, maps_of=(image, out))
        return out

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _normal(self) -> LinearOperator:
        if self.adjoint:
            return self._squared()
        return LineTimesNormal(self.own, self.ishape)

    def _apply_native(self, x: torch.Tensor, out=None, maps_of=None) -> torch.Tensor:
        own = self.own
        parts = 1 if own.added else own.nz
        image = -1, own.nz, own.ny, own.nx
        samples = own.coils, -1, parts, own.ny, own.nx
        got = torch.zeros(self.oshape, dtype=x.dtype, device=own.device)
        given = x.to(own.device).view(samples if self.adjoint else image)
        into = got.view(image if self.adjoint else samples)
        came, goes = (1, 0) if self.adjoint else (0, 1)  # the frames' axes
        for some, y in zip(given.unbind(came), into.unbind(goes), strict=True):
            self._frame(some, y, maps_of)
        return got.to(x.device) if out is None else out.copy_(got)

    def from_lines(self) -> tuple[LinearOperator, torch.Tensor] | None:
        """The adjoint from the acquired lines alone, ``(coils, lines, x)``, and their
        rows on the grid (``_lattice.from_lines``); None where the grid is needed."""
        found = self.on_lines() if self.adjoint else None
        if found is None or len(found.ishape) > 3:
            return None
        own, rows = self.own, found.rows
        parts = 1 if own.added else own.nz
        coils = torch.arange(own.coils, device=rows.device)[:, None]
        return found, (rows + coils * parts * own.ny).flatten().cpu()

    def on_lines(self) -> _OnLines | None:
        """The same with the acquired lines alone for the grid, ``(coils, lines, x)``,
        a series with its frames in front; None where that takes the grid as well."""
        train = self.own.in_one() if self.own.live is None else None
        return None if train is None else _OnLines(self, train)

    def _frame(self, x: torch.Tensor, got: torch.Tensor, maps_of) -> None:
        """One image of a series, to ``got``, which holds zeros."""
        own = self.own
        train = own.in_one() if maps_of is None else None
        if train is not None:
            return train.to_image(x, got) if self.adjoint else train.to_samples(x, got)
        parts = 1 if own.added else own.nz
        # The samples of the lines, at every place along the readout.
        bank = x.new_empty((own.coils, parts, len(own.lines), own.nx))
        F = FFT(tuple(bank.shape[1:]), axes=(2,))
        if not own.added and own.nz > 1:
            F = FFT(F.ishape, axes=(0,)) @ F
        w = None if own.added else own.weights[..., None]
        if self.adjoint:
            for c in range(own.coils):
                lines = x[c][:, own.lines]
                bank[c] = F.H(lines if w is None else lines * w)
        image = got if self.adjoint else x
        phases = own.weights[:, None] if own.added else None
        room = own.room(own.at_once, own.device)
        for at, count in own.places():
            maps, G = own.bring(at, room[0][:count]), room[1][:count]
            own.matrices(at, count, G)
            here = bank.narrow(-1, at, count).permute(3, 1, 0, 2)
            some = image.narrow(-1, at, count).permute(2, 0, 1)
            if self.adjoint:
                v = here.clone(memory_format=torch.contiguous_format)
                v = v * phases.conj() if own.added else v
                if maps_of is None:
                    some.copy_(_from_lines(maps, G, v))
                    continue
                v = v.expand(-1, own.nz, -1, -1).contiguous()
                by = maps_of[0].to(own.device).view(image.shape)
                by = by.narrow(-1, at, count).permute(2, 0, 1)
                _put(_coil_images(G, v), by, maps_of[1], at)
            else:
                v = _to_lines(maps, G, some.contiguous())
                here.copy_((v * phases).sum(1, keepdim=True) if own.added else v)
        if not self.adjoint:
            for c in range(own.coils):
                lines = F(bank[c])
                got[c][:, own.lines] = lines if w is None else lines * w

    @property
    def _label(self) -> str:
        return "a matrix for every place along the readout, lines by phase encodes"

    def _name(self) -> str:
        return f"LineTimes{'.H' if self.adjoint else ''}"


class _OnLines(LinearOperator):
    """An echo train to its acquired lines alone, ``(coils, lines, x)`` for every frame,
    which are the ``rows`` of the grid, and ``A^H`` from them."""

    _native = True

    def __init__(self, A: LineTimes, train: _Train) -> None:
        self.train, (self.rows, self.place) = train, train.rows()
        self.image = tuple(A.own.field.shape)
        self.ishape, self.oshape = A.ishape, A.oshape
        frames = math.prod(A.oshape if A.adjoint else A.ishape) // math.prod(self.image)
        lines = A.own.coils, self.place.numel(), A.own.nx
        lines = (frames, *lines) if frames > 1 else lines
        if A.adjoint:
            self.ishape = lines
        else:
            self.oshape = lines
        self.adjoint = A.adjoint

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        got = x.new_empty(self.oshape) if out is None else out
        run = self.train.to_image if self.adjoint else self.train.to_samples
        lines = -1, *(self.ishape if self.adjoint else self.oshape)[-3:]
        came, goes = (-1, *self.image), lines
        if self.adjoint:
            came, goes = goes, came
        for some, y in zip(x.view(came), got.view(goes), strict=True):
            run(some, y, self.place)
        return got

    def _name(self) -> str:
        return f"LineTimes{'.H' if self.adjoint else ''} of the acquired lines"


class LineTimesNormal(LinearOperator):
    """``A^H A``, a few places along the readout at a time."""

    _native = True

    def __init__(self, own: Lines, ishape) -> None:
        self.own, self.ishape, self.oshape = own, tuple(ishape), tuple(ishape)
        if own.live is not None:
            self._live = own.live
        one = self.ishape == tuple(own.maps.shape[1:])
        if one and (own.in_one() is None or own.device.type == "cpu"):
            self._apart = Apart(own, self.ishape)

    def _reversed(self) -> LinearOperator:
        return self

    def on_pairs(self, R: RealPairs) -> LinearOperator | None:
        """``R.H @ self @ R`` in one launch, for ``_real.halved``."""
        train = self.own.in_one() if self.own.live is None else None
        if train is None or R.oshape != train.normal.ishape:
            return None
        made = R.H @ train.normal @ R
        made._whole = True
        known = _runtime.jit_enabled() or _runtime.has_kernel(made, self.own.device)[0]
        return made if known else None

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        return _applied(self, x)

    def _to_maps(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """``conj(x) K (g m) + conj(g) K (x m)`` for the maps ``m``, with ``K`` what is
        between them."""
        own = self.own
        both = [t.to(own.device).view(own.nz, own.ny, own.nx) for t in (x, g)]
        out = torch.zeros_like(own.maps)
        room = own.room(own.at_once, own.device)
        for at, count in own.places():
            maps, G = own.bring(at, room[0][:count]), room[1][:count]
            own.matrices(at, count, G)
            some = [t.narrow(-1, at, count).permute(2, 0, 1).contiguous() for t in both]
            for one, other in (some, some[::-1]):
                v = own.there_and_back(_to_lines(maps, G, other))
                _put(_coil_images(G, v), one, out, at)
        return out

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        own = self.own
        frames = x.to(own.device).view(-1, own.nz, own.ny, own.nx)
        N = own.in_one()
        if N is not None:
            from ._apply import _run

            into = torch.empty_like(frames) if out is None else out.view(frames.shape)
            for image, to in zip(frames, into, strict=True):
                done = _run(
                    N.normal, image, to if to.data_ptr() != image.data_ptr() else None
                )
                if done.data_ptr() != to.data_ptr():
                    to.copy_(done)
            return into.view(self.oshape).to(x.device) if out is None else out
        got = torch.empty_like(frames)
        if own.blocks is not None and own.compiled():
            for few, places, where in own.pieces():
                tables = _Tables(own, places, few)
                for first, at in where:
                    tables.bring(first, at)  # once for a whole series
                    for image, into in zip(frames, got, strict=True):
                        some = tables.pick(image, first, at)
                        done = tables(some.flatten(0, 1).contiguous(), first)
                        tables.pick(into, first, at).copy_(done.view(some.shape))
            got = got.view(self.oshape)
            return got.to(x.device) if out is None else out.copy_(got)
        room = own.room(own.at_once, own.device)
        for at, count in own.places():
            maps, G = own.bring(at, room[0][:count]), room[1][:count]
            own.matrices(at, count, G)
            for image, into in zip(frames, got, strict=True):
                some = image.narrow(-1, at, count).permute(2, 0, 1).contiguous()
                v = own.there_and_back(_to_lines(maps, G, some))
                v = _from_lines(maps, G, v)
                into.narrow(-1, at, count).permute(2, 0, 1).copy_(v)
        got = got.view(self.oshape)
        return got.to(x.device) if out is None else out.copy_(got)

    @property
    def _label(self) -> str:
        return "a matrix for every place along the readout, lines by phase encodes"

    def _name(self) -> str:
        return "LineTimes.H @ LineTimes"


class _Few(LinearOperator):
    """``A^H A`` on the places of ``maps`` and ``matrices``."""

    _native = True

    def __init__(self, own: Lines, maps: torch.Tensor, matrices: torch.Tensor) -> None:
        self.own, self.maps, self.matrices = own, maps, matrices
        self.ishape = self.oshape = (len(self.maps), own.nz, own.ny)

    def _reversed(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        v = self.own.there_and_back(_to_lines(self.maps, self.matrices, x))
        got = _from_lines(self.maps, self.matrices, v)
        return got if out is None else out.copy_(got)

    def _name(self) -> str:
        return "LineTimes.H @ LineTimes"


class _FewTrain(LinearOperator):
    """``A^H A`` on the places of ``maps`` ``(coils, z, y, places)`` and ``field``, by
    the kernel of ``_Train``: the solver has the places in front."""

    _native = True

    def __init__(self, train: _Train, maps: torch.Tensor, field: torch.Tensor) -> None:
        nz, ny, places = field.shape
        self.normal = echoes_normal(maps, field, *train.given, train.folds, train.whole)
        self.normal._whole = True
        self.ishape = self.oshape = (places, nz, ny)
        self.x, self.y = (
            torch.empty(self.normal.ishape, dtype=maps.dtype) for _ in "xy"
        )

    def _reversed(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        from ._apply import _run

        self.x.copy_(x.permute(1, 2, 0))
        got = _run(self.normal, self.x, self.y).permute(2, 0, 1)
        return got.contiguous() if out is None else out.copy_(got)

    def _name(self) -> str:
        return "LineTimes.H @ LineTimes"


class Apart:
    """The normal operator as ``_layout.Flat`` has one, for ``_places``: a solve does
    its iterations for a few places along the readout, and then for the next."""

    lead, count, kernels = 0, 1, None
    corner = 0  # not one of the planes that ``_layout.plan`` turns
    pairs = True  # no maps for C++ to copy: ``fill`` brings a part (``_native.py``)
    order = (2, 0, 1)

    def __init__(self, own: Lines, shape) -> None:
        self.own, self.shape, self.coils = own, tuple(shape), own.coils
        self.image = (own.nx, own.nz, own.ny)
        self.train = own.in_one()
        self.between, self.at_once = own.times, own.at_once
        if self.train is not None:
            self.at_once = min(own.nx, PLACES * _shared(self.train.count))

    def said(self, phased: bool = False) -> tuple:
        """`Product` of runtime/common/arrange.h: always a few places at a time, as the
        whole volume makes the matrices anew every time."""
        return self.order, self.image, self.coils, 1, 0, self.at_once, False, phased

    def room(self, places: int, device) -> tuple:
        own = self.own
        if self.train is None:
            return own.room(places, device)
        shape = own.nz, own.ny, places
        return torch.empty((own.coils, *shape), dtype=torch.complex64), torch.empty(
            shape
        )

    def fill(self, room: tuple, first: int, phase=None) -> None:
        maps, G = room
        if self.train is not None:
            places = maps.shape[-1]
            G.copy_(self.own.field.narrow(-1, first, places))
            maps.copy_(self.own.maps.narrow(-1, first, places))
            if phase is not None:
                maps.mul_(phase.reshape(self.shape).narrow(-1, first, places))
            return
        self.own.bring(first, maps)
        self.own.matrices(first, len(maps), G)
        if phase is not None:
            some = phase.reshape(self.shape).narrow(-1, first, len(maps))
            maps.mul_(some.permute(2, 0, 1)[:, :, None].to(maps.device))

    def around(self, room: tuple, _) -> LinearOperator:
        if self.train is not None:
            return _FewTrain(self.train, *room)
        return _Few(self.own, *room)


def _slices_apart(factors, oshape) -> list:
    """``factors`` of an encoding of sets of maps ``(sets, y, x)`` that adds the coil
    images up before the transform, so written that it adds the samples, all sets with
    the same weight: each has a phase of its own once there is a field map."""
    *masks, F, M = factors
    shape = M.ishape
    plain = M.weights.dim() == 4 and M.axis == 0 and not M.packed
    if not plain or len(shape) != 3 or type(F) is not FFT or not F.centered:
        return factors
    if getattr(M, "_live", None) is not None or F._forward is not None:
        return factors
    if tuple(M.weights.shape[1:]) != shape or tuple(F.axes) != (1, 2):
        return factors
    if not all(isinstance(f, Multiply) and f.ishape == oshape for f in masks):
        return factors
    C = Coils(M.weights, shape)
    ones = torch.ones((), dtype=torch.complex64, device=M.weights.device)
    row = Mix(ones.expand(1, *shape), C.oshape, axis=1)
    apart = []
    for f in masks:
        w = as_given(f)
        apart.append(Multiply(w.unsqueeze(1) if w.dim() == 3 else w, row.oshape))
    return [*apart, row, FFT(C.oshape, axes=(2, 3)), C]


def _own_phases(w: torch.Tensor) -> torch.Tensor | None:
    """The phase that each slice has on every line, such as that of its band in the
    pulse, where the phases of ``w`` ``(slices, lines)`` go on evenly from slice to
    slice but for it; None where there is none."""
    if len(w) < 3 or bool((w == 0).any()):
        return None  # two slices always go on evenly
    v = w.cpu().to(torch.complex128)
    steps = v[1:] * v[:-1].conj()
    steps = steps / steps.abs() * (steps[0] / steps[0].abs()).conj()
    more = steps.mean(1, keepdim=True)
    if float((steps - more).abs().max()) > 1e-5:
        return None
    own = torch.nn.functional.pad(more.angle().flatten().cumsum(0), (1, 0))
    if float(own.abs().max()) < 1e-5:
        return None
    return torch.polar(torch.ones_like(own), own).to(w.device, torch.complex64)


def with_line_times(encoding, field, times) -> LinearOperator | None:
    """``encoding`` of an image with the phase ``exp(2 pi i f t)``, for ``times`` that
    depend on the phase-encode line alone; None where it is not a Cartesian encoding of
    whole lines."""
    factors = list(encoding._factors())
    if len(factors) > 1 and getattr(factors[0], "_view", False):
        factors = factors[1:]
    if not 2 <= len(factors) <= 4:
        return None
    if type(factors[-1]) is Mix:
        factors = _slices_apart(factors, encoding.oshape)
    if type(factors[-1]) is not Coils:
        return None
    *before, F, C = factors
    if type(F) is not FFT or not F.centered or F._forward is not None or C.pairs:
        return None
    if any(getattr(f, "_live", None) is not None for f in before):
        return None
    row = [f for f in before if isinstance(f, Mix)]
    masks = [f for f in before if not isinstance(f, Mix)]
    # A series of images has its frames in front, and all of them share the rest.
    ahead = 0 if row else len(C.ishape) - len(F.axes)
    frames, shape = C.ishape[:ahead], C.ishape[ahead:]
    if len(frames) > 1 or (frames and getattr(C, "_live", None) is not None):
        return None
    maps, rank = C.weights, len(shape)
    if frames and maps.shape[1:2] == (1,):
        maps = maps[:, 0]
    if rank not in (2, 3) or maps.shape != (C.oshape[0], *shape):
        return None
    nz, (ny, nx) = shape[0] if rank == 3 else 1, shape[-2:]
    if len(row) > 1 or not all(isinstance(f, Multiply) for f in masks):
        return None
    if tuple(F.axes) != tuple(range(2 if row else 1 + ahead, 1 + ahead + rank)):
        return None
    times = torch.broadcast_to(torch.as_tensor(times), encoding.oshape[1:])
    if frames:
        if bool((times != times[:1]).any()):
            return None
        times = times[0]
    if bool((times != times[..., :1]).any()):
        return None
    times = times[..., 0]
    if times.dim() == 2:
        if bool((times != times[:1]).any()):
            return None
        times = times[0]
    weights = torch.ones(1 if row else nz, ny, device=maps.device)
    for f in masks:
        w = as_given(f)
        if f.ishape != f.oshape or w.is_complex() or f.pairs:
            return None
        w = torch.broadcast_to(
            _once(w), (*f.oshape[:-1], w.shape[-1] if w.stride(-1) else 1)
        )
        if bool((w != w[:1]).any()) or bool((w != w[..., :1]).any()):
            return None
        w = w[0]
        if frames:
            if bool((w != w[:1]).any()):
                return None
            w = w[0]
        weights = weights * w[..., 0].reshape(weights.shape).to(weights)
    if row:
        w = row[0].weights
        if row[0].packed or row[0].places is not None or w.shape[0] != 1:
            return None
        w = w.expand(*w.shape[:2], *(ny, nx)[4 - w.dim() :]) if w.dim() < 4 else w
        if w.dim() != 4 or bool((w != w[..., :1]).any()):
            return None
        weights = weights * w[0, ..., 0]
    lines = (weights != 0).any(0).nonzero().flatten()
    if not len(lines):
        return None
    weights, live = weights[:, lines], getattr(C, "_live", None)
    if row and live is None:
        own = _own_phases(weights)
        if own is not None:
            weights, maps = weights * own.conj()[:, None], maps * own[:, None, None]
    field = torch.broadcast_to(torch.as_tensor(field), (*frames, *shape))
    if frames:
        if bool((field != field[:1]).any()):
            return None  # another field for every frame
        field = field[0]
    own = Lines(
        maps.reshape(-1, nz, ny, nx),
        field.to(maps.device, torch.float32).reshape(nz, ny, nx),
        times.to(maps.device, torch.float32)[lines],
        lines,
        weights,
        bool(row),
        live,
    )
    return LineTimes(own, C.ishape, encoding.oshape)


#: Bins of the field map, and of the time where there are more samples than this, that
#: the segments are fitted over; between two bins the factors run evenly.
BINS = 2048


def _between(table: torch.Tensor, low: float, high: float, at: torch.Tensor):
    """``table`` ``(segments, bins)`` over ``low .. high``, read at ``at``."""
    u = (at.to(torch.float64) - low) * ((table.shape[1] - 1) / (high - low))
    u = u.clamp_(0, table.shape[1] - 1)
    i = u.long().clamp_(max=table.shape[1] - 2)
    part = (u - i).to(torch.float32)
    table = table.to(torch.complex64)
    return torch.stack([torch.lerp(t[i], t[i + 1], part + 0j) for t in table])


def fitted(field, times, inside, tolerance: float):
    """``b`` ``(segments, *times)`` and ``c`` ``(segments, *field)`` whose products add
    up to ``exp(2 pi i field times)``: as few as stay within ``tolerance`` for every
    time and every field between the extremes of ``inside``.

    The best factors of a matrix are its singular vectors (mri-nufft's
    ``compute_svd_coefficients``); how many are needed is measured here, not taken from
    the product of bandwidth and time."""
    device, times = field.device, times.to(field.device)
    low, high = float(inside.min()), float(inside.max())
    bins = torch.linspace(low, high, BINS, dtype=torch.float64)
    known, where = times.to(torch.float64).unique(return_inverse=True)
    few = len(known) <= BINS
    t = known.cpu()
    if not few:
        t = torch.linspace(float(t[0]), float(t[-1]), BINS, dtype=torch.float64)
    angle = 2 * math.pi * t[:, None] * bins
    E = torch.polar(torch.ones_like(angle), angle)
    U = torch.linalg.svd(E[:, :: 2 if len(t) < BINS // 2 else 1], full_matrices=False)[
        0
    ]
    C, left, count = U.mH @ E, E, 0
    while count < U.shape[1] and float(left.abs().max()) > tolerance:
        # A few at a time would do as well; there are some ten in all.
        left = left - U[:, count, None] * C[count]
        count += 1
    count = max(1, count)
    b, c = U[:, :count].T.contiguous().to(device), C[:count].to(device)
    if few:
        b = b.to(torch.complex64)[:, where]
    else:
        b = _between(b, float(t[0]), float(t[-1]), times)
    return b, _between(c, low, high, field)
