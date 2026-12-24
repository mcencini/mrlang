"""What an operator does on a processor, counted from its factors: the host's
side of ``_counts.py``.

A card is one worker with one memory.  A processor differs in five things that
decide which way is fastest, and each is a count here, not a size:

- *Where the data are.*  What a trip reads was last touched some bytes ago, and
  comes from the core's own cache, the shared one or the memory by that
  distance (Mattson et al. 1970, stack distances; as a function of it the rate
  is Bryant and O'Hallaron's memory mountain).  All threads share the last two:
  the rates are measured with all of them at work.
- *Who shares the work.*  A loop goes over the threads along its first axis only
  (compiler/lib/Dialect/MRI/DevicePasses.cpp, mri-parallelize-outer-loops), a
  transform by whole images or by lines (runtime/cpu/fft.cpp, ``transform``), a
  line kernel by images, panels or planes (lines.cuh, ``side_by_side``).  Three
  coils on four threads leave one idle; one coil leaves three.  What that costs
  is asked of the processor: where two threads share a core, or one can use most
  of the memory's bandwidth, much less than three quarters are lost.
- *How long a line is.*  The library's price of a point depends on the prime
  factors of the length (``_cost.line``): 310 and 496, both with a 31, cost
  oneMKL four times what 320 and 512 do.
- *Whether pages are new.*  An array above what the C library keeps for itself
  is given back and asked for again in every call, and the system clears each
  page of it.  Compiled code keeps more for itself, and what is beyond that comes
  in pages of 2 MiB, which take one fault where 512 were.
- *Regions.*  Threads meet at the end of every parallel loop.
"""

from __future__ import annotations

import bisect
import ctypes
import math
import mmap
import platform
import statistics
from dataclasses import dataclass, field, replace

import torch

from . import _cost
from ._counts import COMPLEX, _chain, _inner, _loops, _spatial

#: What glibc's malloc keeps between calls: arrays up to this size at most
#: (M_MMAP_THRESHOLD_MAX), and twice that of them together (M_TRIM_THRESHOLD).
KEPT = 32 << 20
#: What compiled code keeps of its temporaries (runtime/cpu/scratch.cpp).
STORE = 256 << 20
ALONG, ACROSS, WITHIN = 0, 1, 2
LINE = 64  # bytes of a cache line
#: ``MRLANG_LINES_OWN`` and ``MRLANG_LINES_PANEL`` of lines.cuh.
OWN, PANEL = 5 * 512 * 1024, 256 * 1024


@dataclass(frozen=True)
class Trip:
    """One parallel loop over data, or one transform."""

    #: (bytes, bytes gone over since they were last touched)
    moved: tuple[tuple[float, float], ...] = ()
    #: (points, length, how its lines lie: ``ALONG`` the memory, ``ACROSS`` it, or
    #: ``WITHIN`` an image that one call transforms along all its axes)
    lines: tuple[tuple[float, int, int], ...] = ()
    mixed: float = 0.0  # products of a matrix across coefficients
    rank: int = 1  # how many of those there are
    turned: float = 0.0  # numbers gathered into lines and put back
    pieces: float = math.inf  # what the threads can share at most
    regions: int = 1
    filled: tuple[float, ...] = ()  # bytes of each array PyTorch makes for it
    held: tuple[float, ...] = ()  # and of each the compiled code makes
    panels: bool = False  # a line kernel's


@dataclass
class _Loop:
    """The factors between two transforms, as one."""

    ins: int = 0
    outs: int = 0
    beside: float = 0.0
    mixed: float = 0.0
    shape: tuple[int, ...] = field(default_factory=tuple)
    summed: int = 1  # entries of the first axis that end in one place


@dataclass(frozen=True)
class Processor:
    """What a processor does by itself, with all its threads at work."""

    #: (bytes gone over, bytes a second), smallest first
    moving: tuple[tuple[float, float], ...]
    #: Nanoseconds a point for each that ``_cost.line`` gives one core, by how the
    #: lines lie: ``ALONG``, ``ACROSS``, ``WITHIN``.
    along: float
    across: float
    within: float
    #: The same as ``moving`` and ``along`` with one thread at work.
    moving_alone: tuple[tuple[float, float], ...]
    along_alone: float
    fresh: float  # bytes a second in pages the system has to clear
    region: float  # seconds a loop costs that has next to nothing to do
    threads: int = 1
    library: str = "torch"
    wide: bool = True  # registers of 256 bits or more: not Arm's

    def __post_init__(self):
        for name in ("moving", "moving_alone"):
            kept = tuple((float(size), float(r)) for size, r in getattr(self, name))
            object.__setattr__(self, name, kept)

    def share(self, busy: int) -> float:
        """How many threads working alone do what ``busy`` do: as many while each
        has a core to itself, then what all of them do, in proportion."""
        most = max(self.along_alone / self.along, 1.0)
        return (
            min(float(busy), most)
            if busy <= round(most)
            else busy / self.threads * most
        )

    def rate(self, far: float, busy: int) -> float:
        """Bytes a second from what was last touched ``far`` bytes ago, with
        ``busy`` threads at work."""
        together = _between(self.moving, far)
        if busy >= self.threads:
            return together
        return min(self.share(busy) * _between(self.moving_alone, far), together)

    def speed(self, busy: int) -> float:
        """Of the arithmetic all threads do in a second, what ``busy`` do."""
        return self.share(busy) / self.share(self.threads)

    def shifts(self, pieces: float) -> list[tuple[float, int]]:
        """The threads at work on ``pieces``, and for which part of the work."""
        t = self.threads
        if t == 1 or pieces >= 64 * t:
            return [(1.0, t)]
        pieces = max(round(pieces), 1)
        rest = pieces % t
        found = [((pieces - rest) / pieces, t), (rest / pieces, rest)]
        return [shift for shift in found if shift[0]]


def _between(sizes: tuple[tuple[float, float], ...], far: float) -> float:
    at = bisect.bisect_left(sizes, (far, 0.0))
    if at == 0 or at == len(sizes):
        return sizes[min(at, len(sizes) - 1)][1]
    (a, x), (b, y) = sizes[at - 1], sizes[at]
    part = math.log(far / a) / math.log(b / a)
    return x ** (1.0 - part) * y**part


def of_probes(
    moving, moving_alone, along, along_alone, across, within, **rest
) -> Processor:
    """A ``Processor`` from tables of what was timed, by size and by length."""
    library = rest["library"]

    def curve(table: dict):
        """Going over less is never slower: a small probe only says what starting
        it takes."""
        best, found = 0.0, []
        for size in sorted(table, reverse=True):
            best = max(best, table[size])
            found.append((size, best))
        return tuple(reversed(found))

    def against(table: dict) -> float:
        return statistics.median(table[n] / _cost.line(n, library) for n in LENGTHS)

    return Processor(
        moving=curve(moving),
        moving_alone=curve(moving_alone),
        along=against(along),
        along_alone=against(along_alone),
        across=against(across),
        within=against(within),
        **rest,
    )


#: What is probed: megabytes gone over, and lengths of transforms.
SIZES = (0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256)
LENGTHS = (80, 96, 128, 160, 240, 256, 320, 360)


def moved_in_a_second(size: float) -> float:
    """Bytes a second, two arrays read and one written, ``size`` in all."""
    from ._choices import _best

    n = max(int(size) // (3 * COMPLEX), 1)
    a, b = (torch.ones(n, dtype=torch.complex64) for _ in range(2))
    out = torch.empty_like(a)
    took = _best(lambda: torch.add(a, b, out=out), torch.device("cpu"))
    return 3 * COMPLEX * n / took


def transformed(shape: tuple[int, ...], axes: tuple[int, ...], threads: int) -> float:
    """Nanoseconds a point and axis of the library's transform."""
    from ._choices import _best
    from ._runtime import runtime

    long, at = ctypes.c_int64, ctypes.c_void_p
    kind = ctypes.CFUNCTYPE(None, at, long, at, at, long, long, ctypes.c_double, long)
    fft = kind(ctypes.cast(runtime("cpu").mrlang_cpu_fft_strided_f32, at).value)
    x = torch.zeros(shape, dtype=torch.complex64)
    d, mask = len(shape), sum(1 << a for a in axes)
    sizes, steps = (long * d)(*shape), (long * d)(*x.stride())

    def run():
        fft(x.data_ptr(), d, sizes, steps, mask, 1, 1.0, threads)

    took = _best(run, torch.device("cpu"), least=5e-4)
    return 1e9 * took / x.numel() / len(axes)


def _along(n: int, threads: int) -> float:
    return transformed((max(16, 65536 // n) * threads, n), (1,), threads)


def _across(n: int, threads: int) -> float:
    return transformed((threads, n, max(16, 65536 // n)), (1,), threads)


def _within(n: int, threads: int) -> float:
    return transformed((threads, n, n), (1, 2), threads)


def cleared_in_a_second(size: int = 64 << 20) -> float:
    """Bytes a second the system gives new pages at, above writing them.  Asked of
    the system itself: an allocator may keep what is asked for again at once
    (mimalloc, in PyTorch for Arm) and still give it back between real calls."""
    from ._choices import _best

    def new():
        if not hasattr(mmap, "MAP_PRIVATE"):  # Windows
            torch.empty(size, dtype=torch.uint8).fill_(0)
            return
        with mmap.mmap(-1, size, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as pages:
            torch.frombuffer(pages, dtype=torch.uint8).fill_(0)

    here, kept = torch.device("cpu"), torch.empty(size, dtype=torch.uint8).fill_(0)
    return size / max(_best(new, here) - _best(lambda: kept.fill_(0), here), 1e-6)


def _curve() -> dict[float, float]:
    """The sizes that take less than an eighth of the memory that is free."""
    from ._stream import free_memory

    most = max(free_memory(torch.device("cpu")) / 8, SIZES[0] * 2**20)
    sizes = [k * 2**20 for k in SIZES if k * 2**20 <= most]
    return {size: moved_in_a_second(size) for size in sizes}


def measured(threads: int, library: str) -> Processor:
    """This machine's processor, asked in about a second."""
    from ._choices import _best

    def table(f, threads=threads) -> dict[int, float]:
        return {n: f(n, threads) for n in LENGTHS}

    small, moving = torch.ones(8), _curve()
    try:
        torch.set_num_threads(1)
        moving_alone = _curve() if threads > 1 else moving
    finally:
        torch.set_num_threads(threads)
    return of_probes(
        moving,
        moving_alone,
        table(_along),
        table(_along, 1),
        table(_across),
        table(_within),
        fresh=cleared_in_a_second(),
        region=_best(lambda: small.add_(1.0), torch.device("cpu"), least=5e-4),
        threads=threads,
        library=library,
        wide=platform.machine().lower() not in ("arm64", "aarch64"),
    )


#: An AMD EPYC 7763 as GitHub lends it, two cores of two threads each, by the
#: threads in use (medians of three machines, bench/timings-cpu.jsonl.gz).
_ALONE = (76e9, 51e9, 40e9, 34e9, 31e9)


def _by_size(rates: tuple[float, ...]) -> tuple[tuple[float, float], ...]:
    return tuple((2.0 ** (24 + i), rate) for i, rate in enumerate(rates))


SHIPPED = {
    n: Processor(
        moving=_by_size(rates),
        moving_alone=_by_size(_ALONE),
        along=along,
        across=1.04 * along,
        within=along,
        along_alone=0.99,
        fresh=fresh,
        region=region,
        threads=n,
    )
    for n, rates, along, fresh, region in (
        (1, _ALONE, 0.99, 2.4e9, 2.9e-6),
        (2, (146e9, 93e9, 54e9, 43e9, 39e9), 0.54, 4.0e9, 2.9e-6),
        (4, (145e9, 76e9, 48e9, 44e9, 39e9), 0.51, 4.8e9, 5.0e-6),
    )
}


def shipped(threads: int, library: str) -> Processor:
    """The processor taken where nothing may be measured, with as many threads."""
    near = SHIPPED[min(SHIPPED, key=lambda n: abs(math.log(n / threads)))]
    more = near.threads / threads
    return replace(
        near,
        along=near.along * more,
        across=near.across * more,
        within=near.within * more,
        threads=threads,
        library=library,
        wide=platform.machine().lower() not in ("arm64", "aarch64"),
    )


#: What a product in a line kernel costs by the number of coefficients, against
#: four, which fill a register: compiled loops over 2 or 3 leave part of it empty.
#: 3 and 4 from bench/timings-cpu.jsonl.gz, the others from one Xeon.
BY_RANK = {2: 2.0, 3: 1.75, 5: 0.8, 6: 1.3, 8: 1.2}
#: And of any product where registers are narrow, against what they move.
NARROW = 0.18


def _product(t: Trip, m: Processor) -> float:
    """Nanoseconds of a product with all threads at work, in the unit in which one
    thread moves a cache line that it has at hand: like the products, that takes
    the clock and the registers' width, not the FFT library."""
    share = m.share(m.threads)
    if t.panels:
        # Its products wait for each other, so that a second thread on a core
        # finds more to do than beside the library's transforms.
        share = math.sqrt(share * m.threads)
    unit = 1e9 * LINE / m.moving_alone[0][1] / share
    if not m.wide:
        return NARROW * unit
    return unit * (BY_RANK.get(t.rank, 1.0) if t.panels else 1.0)


def seconds(trips: list[Trip], m: Processor, reached: dict[str, float]) -> float:
    """The time the trips take.  ``reached``: how many times what a probe takes the
    same takes in real operators, what a product takes (``_product``), and a number
    turned over in units of a transform's work (``_choices.REACHED``)."""
    k, total = reached, 0.0
    price = m.along * k["along"], m.across * k["across"], m.within * k["within"]
    for t in trips:
        ns = _product(t, m) * t.mixed * k["paired" if t.panels else "mixed"]
        ns += m.along * t.turned * k["turned"]
        ns += sum(p * price[how] * _cost.line(n, m.library) for p, n, how in t.lines)
        for part, busy in m.shifts(t.pieces):
            moved = sum(b / m.rate(far, busy) for b, far in t.moved)
            total += part * (1e-9 * ns / m.speed(busy) + k["moving"] * moved)
        total += t.regions * m.region * k["region"]
    new, huge = _cleared(trips)
    return total + (new * k["fresh"] + huge * k["huge"]) / m.fresh


def _cleared(trips: list[Trip]) -> tuple[float, float]:
    """Bytes of new pages, small and huge ones: of the arrays that the C library
    and those that the compiled code's store do not keep from call to call."""
    arrays = [size for t in trips for size in t.filled]
    small = [size for size in arrays if size <= KEPT]
    new = sum(arrays) - (sum(small) if sum(small) <= 2 * KEPT else 0.0)
    huge = room = 0.0
    for size in sorted(size for t in trips for size in t.held):
        fits = room + size <= STORE
        room, huge = (room + size, huge) if fits else (room, huge + size)
    return new, huge


def coils_at_once(each: int, coils: int, threads: int | None = None) -> int:
    """How many coils a call of a compiled kernel takes, of which each passes
    through ``each`` bytes (``_stream.choose``)."""
    from . import _stream

    if each * coils <= _stream.WHOLE_UP_TO:
        return coils
    some = max(_stream.SLAB_TARGET // each, threads or torch.get_num_threads(), 1)
    return min(coils, some)


def groups(coils: int, some: int) -> list[tuple[int, int]]:
    """How many calls take how many coils, ``some`` at a time."""
    found = [(coils // some, some), (1, coils % some)]
    return [g for g in found if g[0] and g[1]]


def _loop(run: list) -> _Loop:
    out = _Loop()
    out.ins, out.outs = math.prod(run[0][1]), math.prod(run[-1][2])
    for _, ins, outs, beside, _, products in run:
        points = max(math.prod(ins), math.prod(outs))
        out.beside += beside
        if products > points:
            out.mixed += products
    first, last = run[0][1], run[-1][2]
    if len(last) < len(first):
        out.summed = first[0]
        out.shape = first
    else:
        out.shape = last
    return out


def _transform(shape, axes: int, whole: float, threads: int) -> list[Trip]:
    """A library transform over the last ``axes`` axes of ``shape``, as
    ``transform`` in runtime/cpu/fft.cpp shares it: images whole where that
    keeps the threads busy, else an axis at a time."""
    lead, dims = shape[: len(shape) - axes], shape[len(shape) - axes :]

    def shared(dims, count: int, across: bool) -> list[Trip]:
        points = count * math.prod(dims)
        rounds = -(-count // threads)
        if len(dims) > 1 and threads > 1 and 4 * rounds * threads > 5 * count:
            inner = shared(dims[1:], count * dims[0], across)
            return inner + shared(dims[:1], points // dims[0], True)
        # The first axis finds the array where the pass before has left it, the
        # others what a thread has just had in its hands.
        each = COMPLEX * math.prod(dims) * min(threads, count)
        some = min(each, whole)
        moved = [(2.0 * COMPLEX * points, whole)]
        lines = []
        for j, n in enumerate(reversed(dims)):
            if j:
                moved.append((2.0 * COMPLEX * points, some))
            if n > 1:
                how = WITHIN if len(dims) > 1 else ACROSS if across else ALONG
                lines.append((points, n, how))
        pieces = count if len(dims) > 1 else math.inf
        return [Trip(tuple(moved), tuple(lines), pieces=pieces)]

    return shared(tuple(dims), math.prod(lead), False)


def _scattered(shape, axes, threads: int) -> Trip:
    """Transforms that leave the last axis alone: one place of it after the
    other, of which a cache line holds several.  So a line comes to the core once
    for each of them, all but the first time from where the last place left it."""
    points, n = math.prod(shape), [shape[a] for a in sorted(axes)]
    size = float(COMPLEX * points)
    if len(n) == 1:  # many neighbours handed over at once (``lines`` there)
        return Trip(((2 * size, size),), ((points, n[0], ACROSS),))
    again = LINE // COMPLEX - 1
    near = float(LINE * math.prod(n) * threads)
    moved = ((2 * size, size), (2 * again * size, min(near, size)))
    each = COMPLEX * math.prod(n) * threads
    moved += tuple((2 * size, each) for _ in n[1:])
    return Trip(moved, tuple((points, k, ACROSS) for k in n))


def plain(op, threads: int) -> list[Trip]:
    """The trips of the plain kernel: each loop over all there is, each
    transform over all images."""
    chain, found, i = _chain(op), [], 0
    big = max(math.prod(s[2]) for s in chain if s[0] == "fft")
    whole = float(COMPLEX * big)
    while i < len(chain):
        if chain[i][0] == "fft":
            _, axes, shape = chain[i]
            d = -min(axes)
            if max(axes) < -1:
                found.append(_scattered(shape, axes, threads))
            else:
                found += _transform(shape, d, COMPLEX * math.prod(shape), threads)
            i += 1
            continue
        run = list(_loops(chain, i))
        i += len(run)
        s = _loop(run)
        far = whole + s.beside
        moved = [(COMPLEX * s.ins, far), (COMPLEX * s.outs, far), (s.beside, far)]
        # The last loop fills the answer.  The first, a matrix or a change of
        # size takes an array of its own; masks go in place.
        ends = i == len(chain)
        own = not ends and (i == len(run) or s.outs != s.ins or s.mixed)
        made = (float(COMPLEX * s.outs),)
        regions, pieces = 1, s.shape[0]
        if s.summed > 1 or len(s.shape) > len(run[-1][2]):
            regions, pieces = s.summed, s.shape[1]
            moved.append((COMPLEX * s.outs * s.summed, COMPLEX * s.outs))
        found.append(
            Trip(
                tuple(moved),
                mixed=s.mixed,
                pieces=pieces,
                regions=regions,
                filled=made if ends else (),
                held=made if own else (),
            )
        )
    return found


def _mixes(op) -> int:
    count = 1
    for f in op._factors():
        g, _ = _inner(f)
        if type(g).__name__ == "Mix":
            count = max(count, g.ishape[g.axis], g.oshape[g.axis])
    return count


def lines(op, threads: int) -> list[Trip]:
    """The trips of the generated line kernel (lines.cuh, the host's side)."""
    chain = _chain(op)
    d, count = _spatial(chain), _mixes(op)
    long = next(s[2] for s in chain if s[0] == "fft")
    P = long[-d:]
    images = max(math.prod(long[:-d]) // count, 1)  # of a coil and an item
    small = tuple(op.ishape[-d:])
    items = max(math.prod(op.ishape[:-d]) // count, 1)
    coils = max(images // items, 1)
    v, V = math.prod(small), math.prod(P)
    same = small == P
    # Bytes the function and the maps take, read once for every image.
    middle = [i for i, s in enumerate(chain) if s[0] == "fft"]
    inside = _loop(list(chain[middle[0] + 1 : middle[-1]])) if middle[1:] else _Loop()
    beside = sum(s[3] for s in chain if s[0] == "loop") - inside.beside
    function = inside.beside / images
    ends = beside / images
    between = P[0] * math.prod(small[1:])  # points after the first pass
    held = COMPLEX * between * count
    if d == 2:
        apart = (items, False) if items > 1 or coils == 1 else (0, False)
        ways = [apart, (items * coils, True)]
        for pieces, summed in ways:
            if not pieces or held > OWN:
                continue
            if threads == 1:
                good = same
            else:
                good = 3 * pieces >= 2 * threads * -(-pieces // threads)
            if summed and items * v > 4 * between:
                good = False
            if good:
                return _apart(
                    images, pieces, summed, items, coils, count, small, P, function,
                    ends, inside, same, threads,
                )  # fmt: skip
        if same:  # lines.cuh hands those to the plain kernel
            return plain(op, threads)
    # The threads inside one image after the other: the first axis by panels of
    # neighbouring lines, the rest a plane at a time (flat images: by panels).
    own = float(COMPLEX * between * count)
    everything = own + function + ends
    answer = float(COMPLEX * v * count * items)
    panels = v // small[0] * COMPLEX * P[0] / PANEL
    points_in, points_out = v * count, between * count
    first = Trip(
        (
            (COMPLEX * points_in + ends / 2, everything * coils),
            (COMPLEX * points_out, everything),
        ),
        ((points_out, P[0], ALONG),),
        turned=points_in + points_out,
        pieces=max(panels, 1) * count,
        regions=count,
    )
    last = Trip(
        (
            (COMPLEX * points_out, own + function),
            (2 * COMPLEX * points_in + ends / 2, everything),
        ),
        ((points_out, P[0], ALONG),),
        turned=points_in + points_out,
        pieces=max(panels, 1) * count,
        regions=count,
    )
    plane = V // P[0] * COMPLEX * count
    each = float(plane * threads)
    work = [(2 * V * count, P[-1], WITHIN if d == 3 else ALONG)]
    if d == 3:
        work.append((2 * V * count, P[1], WITHIN))
    inner = Trip(
        (
            (2 * COMPLEX * points_out, own + function),
            (function, function * max(items, 1) + own),
            (
                (2 + 2 * (d - 1)) * COMPLEX * V * count,
                each if d == 3 else threads * PANEL,
            ),
        ),
        tuple(work),
        mixed=inside.mixed / images,
        pieces=P[0] if d == 3 else max(P[0] * P[1] * COMPLEX * count / PANEL, 1),
    )
    return [
        replace(
            t,
            moved=tuple((b * images, far) for b, far in t.moved),
            lines=tuple((p * images, n, how) for p, n, how in t.lines),
            mixed=t.mixed * images,
            turned=t.turned * images,
            regions=t.regions * images,
            filled=(answer,) if t is last else (),
            rank=count,
            panels=True,
        )
        for t in (first, inner, last)
    ]


def _apart(
    images, pieces, summed, items, coils, count, small, P, function, ends, inside,
    same, threads,
) -> list[Trip]:  # fmt: skip
    """Flat images, each the business of one thread from the first pass to the
    last: only what all share leaves its cache."""
    v, V = math.prod(small), math.prod(P)
    between = P[0] * small[1]
    own = float(COMPLEX * between * count * threads)
    maps = coils * ends / 2
    # An item's image is read for every coil, in between are its volumes.
    image = COMPLEX * v * count
    far = image * items + maps + function * items
    near = own + image * threads
    moved = [
        (COMPLEX * v * count * images, near if coils > 1 else far),  # the image
        (ends * images, maps + own),
        (2 * COMPLEX * v * count * images, near),  # the answer added to
        (function * images, function * items + own),
        (6 * COMPLEX * between * count * images, own),
    ]
    if not same:
        moved.append((4 * COMPLEX * V * count * images, min(own, threads * PANEL)))
    lines = (
        (2 * between * count * images, P[0], WITHIN if same else ALONG),
        (2 * V * count * images, P[1], WITHIN if same else ALONG),
    )
    trips = [
        Trip(
            tuple(moved),
            lines,
            mixed=inside.mixed,
            turned=0.0 if same else 2 * (v + between) * count * images,
            rank=count,
            pieces=pieces,
            filled=(float(image * items),),
            panels=True,
        )
    ]
    if summed and threads > 1:
        out = COMPLEX * v * count * items
        parts = min(threads, pieces) - 1
        trips.append(Trip(((3.0 * out * parts, out * (parts + 1)),)))
    return trips
