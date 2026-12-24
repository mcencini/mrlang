"""What each way of applying a normal operator costs, counted, not timed.

Reporting only, for the schedules of the non-Cartesian normal operator, which
are still chosen by the thresholds in ``_nufft.py`` and ``_stream.py``; which
kernel an operator runs is chosen by ``_choices.py``.  For every candidate
schedule this counts the four things the measurements keep pointing at,

- the bytes its passes read and write,
- the work of its transforms (points times the logarithm of the length),
- the kernel launches,
- the bytes it holds: the function, and what is in transit for one coil,

and a device turns the first three into a time with three numbers.  The
numbers below for a card are fitted to the RTX 4060 measurements recorded
in ``MEASURED`` (how well they fit is checked in tests/test_cost.py and
written in the roadmap); a probe per machine is to replace them.

The counts follow the code that runs: the sets and the doubled grid from
``NUFFT._toeplitz_made`` (ported from bartorch
``src/csrc/substitute/nufft_finufft.c``), the pairs and the octet from
bartorch ``src/csrc/ops/paired.cu`` and ``octet.cu``, whose five passes the
generated line kernels share (``runtime/cuda/lines/lines.cuh``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

COMPLEX = 8  # bytes of a complex64 value
REAL = 4


@dataclass(frozen=True)
class Device:
    """What a machine does in a second."""

    name: str
    bandwidth: float  # bytes read or written by a pass
    transform: float  # points times log2(length), library transform
    fused: float  # the same inside a line kernel (shared memory)
    launch: float  # seconds a kernel launch costs
    measured: bool = False


# Fitted to MEASURED below (tools/fit_cost.py).  There is no CPU row: the
# two CPU timings on record (4 coils, 96^3: sets 129 ms, the zero-filled
# passes 187 ms) cannot both be met by these counts with positive numbers,
# so the counts miss what decides there (the cache, most likely) and no
# estimate is printed for a CPU until they do not.
DEVICES = {
    "cuda": Device("RTX 4060 (fitted)", 3.1e11, 7.8e10, 2.8e11, 2.5e-5),
}


@dataclass(frozen=True)
class Estimate:
    name: str
    moved: int  # bytes read and written, all coils
    work: float  # points x log2(length), library transforms
    fused: float  # the same, inside line kernels
    launches: int
    function: int  # bytes of the function held
    transit: int  # bytes in transit for the coils run together
    available: bool = True
    note: str = ""

    def seconds(self, device: Device) -> float:
        return (
            self.moved / device.bandwidth
            + self.work / device.transform
            + self.fused / device.fused
            + self.launches * device.launch
        )

    @property
    def held(self) -> int:
        return self.function + self.transit


def _log2(n: int) -> float:
    return math.log2(max(n, 2))


def _volume_work(shape: tuple[int, ...]) -> float:
    """One transform over every axis of ``shape``."""
    return math.prod(shape) * sum(_log2(n) for n in shape)


def sets(
    spatial: tuple[int, ...],
    coils: int = 1,
    entries: int = 1,
    together: int = 1,
    count: int | None = None,
) -> Estimate:
    """A frequency set at a time, at the image's own size: per set and
    coil, one pass that loads (maps and phase), a transform, the function,
    the transform back and one pass that stores (phase, maps, sum)."""
    v = math.prod(spatial)
    count = 2 ** len(spatial) if count is None else count
    per = (
        (2 + 1) * COMPLEX * v  # image and map in, product out
        + (2 * COMPLEX + REAL) * v  # the function at every frequency
        + (3 + 1) * COMPLEX * v  # product, map and sum in, sum out
    )
    return Estimate(
        "sets",
        moved=count * coils * per,
        work=count * coils * 2 * _volume_work(spatial),
        fused=0.0,
        launches=count * 5 * math.ceil(coils / together),
        function=REAL * count * entries * v,
        transit=2 * COMPLEX * v * together,
    )


def grid(spatial: tuple[int, ...], coils: int = 1, together: int = 1) -> Estimate:
    """One pair of transforms on the doubled grid."""
    v = math.prod(spatial)
    big = tuple(2 * n for n in spatial)
    b = math.prod(big)
    per = (
        2 * COMPLEX * v
        + COMPLEX * b  # zero-fill
        + (2 * COMPLEX + REAL) * b  # the function
        + COMPLEX * b
        + 3 * COMPLEX * v  # crop, map, sum
    )
    return Estimate(
        "doubled grid",
        moved=coils * per,
        work=coils * 2 * _volume_work(big),
        fused=0.0,
        launches=5 * math.ceil(coils / together),
        function=REAL * b,
        transit=2 * COMPLEX * b * together,
    )


def _five_passes(spatial: tuple[int, ...], lengths: tuple[int, ...]):
    """Bytes and transform work of the passes of bartorch's octet.cu for
    one coil: along each outer axis in, along the innermost there and
    back around the function, along each outer axis out.  Every pass
    reads lines as short as they still are and writes them zero-filled."""
    d = len(spatial)
    moved = 0
    work = 0.0
    sizes = list(spatial)
    for a in range(d - 1):  # outer axes in
        before = math.prod(sizes)
        sizes[a] = lengths[a]
        after = math.prod(sizes)
        moved += COMPLEX * (before + after)
        work += after * _log2(lengths[a])
    # The innermost: lines in at n, the function at the zero-filled
    # length, lines out at n.
    lines = math.prod(sizes[:-1])
    moved += COMPLEX * 2 * lines * spatial[-1] + REAL * lines * lengths[-1]
    work += 2 * lines * lengths[-1] * _log2(lengths[-1])
    for a in reversed(range(d - 1)):  # outer axes out
        before = math.prod(sizes)
        work += before * _log2(lengths[a])
        sizes[a] = spatial[a]
        moved += COMPLEX * (before + math.prod(sizes))
    return moved, work


def octet(
    spatial: tuple[int, ...],
    coils: int = 1,
    lengths: tuple[int, ...] | None = None,
    name: str = "octet",
) -> Estimate:
    """Every set at once on the zero-filled grid, the transforms inside
    the kernels of the five passes (three in 2-D, one in 1-D)."""
    lengths = tuple(2 * n for n in spatial) if lengths is None else lengths
    moved, work = _five_passes(spatial, lengths)
    d = len(spatial)
    maps = 2 * COMPLEX * math.prod(spatial)  # a map at each end
    transit = COMPLEX * math.prod(spatial)
    if d > 1:
        transit = COMPLEX * lengths[0] * math.prod(spatial[1:])
        if d == 3:
            transit += COMPLEX * lengths[0] * lengths[1] * spatial[2]
    return Estimate(
        name,
        moved=coils * (moved + maps),
        work=0.0,
        fused=coils * work,
        launches=coils * (2 * d - 1),
        function=REAL * math.prod(lengths),
        transit=transit,
    )


def pairs(spatial: tuple[int, ...], coils: int = 1, entries: int = 1) -> Estimate:
    """Two sets at a time (bartorch paired.cu): the outer axes at the
    image's size, four times; the innermost zero-filled, there and back."""
    d = len(spatial)
    turns = 2 ** (d - 1)
    lengths = (*spatial[:-1], 2 * spatial[-1])
    moved, work = _five_passes(spatial, lengths)
    v = math.prod(spatial)
    moved += REAL * v  # the second set's function
    return Estimate(
        "pairs",
        moved=coils * turns * (moved + 2 * COMPLEX * v),
        work=0.0,
        fused=coils * turns * work,
        launches=coils * turns * (2 * d - 1),
        function=REAL * 2**d * entries * v,
        transit=2 * COMPLEX * v,
    )


def candidates(
    spatial: tuple[int, ...],
    coils: int = 1,
    together: int = 1,
    has: dict | None = None,
) -> list[Estimate]:
    """Every schedule this library has for a normal operator off the grid
    along all axes, without a basis.  ``has`` says which hand-written or
    generated kernels exist on this machine at this size (``pairs``,
    ``octet`` and ``lines``: the zero-filled lengths, or None)."""
    has = has or {}
    out = [sets(spatial, coils, together=together), grid(spatial, coils, together)]
    if len(spatial) == 3:
        e = pairs(spatial, coils)
        if not has.get("pairs"):
            e = _missing(e, "no kernel compiled for this size")
        out.append(e)
        lengths = has.get("octet")
        e = octet(spatial, coils, lengths)
        if not lengths:
            e = _missing(e, "no kernel compiled for this size")
        out.append(e)
    lengths = has.get("lines")
    e = octet(spatial, coils, lengths, name="lines")
    if not lengths:
        e = _missing(e, "no line kernel loaded")
    out.append(e)
    return out


def _missing(e: Estimate, note: str) -> Estimate:
    from dataclasses import replace

    return replace(e, available=False, note=note)


def table(found: list[Estimate], device: Device, chosen: str | None = None) -> str:
    """One line per candidate, cheapest first."""
    rows = []
    for e in sorted(found, key=lambda e: e.seconds(device)):
        mark = "*" if e.name == chosen else " "
        row = (
            f"{mark} {e.name:<12} {e.seconds(device) * 1e3:8.2f} ms  "
            f"{e.held / 2**20:8.1f} MiB  {e.launches:4d} launches"
        )
        if not e.available:
            row += f"  ({e.note})"
        rows.append(row)
    return "\n".join(rows)


# What was timed on the RTX 4060 (docs/design/normal-operator-coverage.md
# and the notes of 2026-12-22): schedule, image, coils, coils run in one
# launch, milliseconds.  A range is kept as its two ends.
MEASURED = [
    ("octet", (192, 192, 192), 4, 1, (65.7, 65.7)),
    ("pairs", (192, 192, 192), 4, 1, (72.0, 72.0)),
    ("sets", (192, 192, 192), 4, 1, (247.0, 248.0)),
    ("octet", (128, 160, 192), 4, 1, (40.5, 40.5)),
    ("sets", (128, 160, 192), 4, 1, (107.0, 107.0)),
    ("octet", (64, 64, 64), 4, 1, (1.2, 1.2)),
    ("sets", (64, 64, 64), 4, 4, (3.4, 3.4)),
    ("octet", (192, 192, 192), 1, 1, (9.4, 9.4)),
    ("pairs", (192, 192, 192), 1, 1, (16.0, 16.0)),
    ("sets", (96, 96, 96), 8, 2, (32.0, 49.0)),
    ("doubled grid", (96, 96, 96), 8, 1, (34.0, 41.0)),
    ("sets", (256, 256), 8, 8, (2.9, 7.3)),
    ("doubled grid", (256, 256), 8, 8, (1.1, 1.7)),
]


def estimate(name: str, spatial: tuple[int, ...], coils: int, together: int):
    if name == "sets":
        return sets(spatial, coils, together=together)
    if name == "doubled grid":
        return grid(spatial, coils, together)
    if name == "pairs":
        return pairs(spatial, coils)
    lengths = None
    if name == "octet":
        # The lengths paired_cuda.so is built for (MRLANG_OCTET_SIZES).
        built = (32, 64, 128, 192, 256, 384, 512)
        lengths = tuple(min(p for p in built if p >= 2 * n - 1) for n in spatial)
    return octet(spatial, coils, lengths, name=name)


def shared(
    spatial: tuple[int, ...],
    rank: int = 1,
    real: bool = True,
    storage: int = REAL,
    host: bool = False,
    lengths: tuple[int, ...] | None = None,
) -> int:
    """Bytes the shared schedule (every set at once on the zero-filled
    grid: the generated line kernels) holds for one coil: all of the packed
    function, and for each coefficient the volumes after the passes along
    the outer axes.  On the host only the first of them is a volume; the
    inner axes go a plane at a time."""
    entries = rank * (rank + 1) // 2
    lengths = tuple(2 * n for n in spatial) if lengths is None else lengths
    function = entries * math.prod(lengths) * (storage if real else COMPLEX)
    transit = COMPLEX * lengths[0] * math.prod(spatial[1:])
    if len(spatial) == 3 and not host:
        # The inner passes go a slab of the first axis at a time
        # (lines.cuh, ``slabs()``: four).
        transit += COMPLEX * lengths[0] * lengths[1] * spatial[2] // 4
    return function + rank * transit


def streamed(
    spatial: tuple[int, ...],
    rank: int = 1,
    real: bool = True,
    storage: int = REAL,
    unit: int = 1,
    slots: int = 2,
) -> int:
    """Bytes bartorch's schedule holds on the device for one coil
    (``nufft_finufft.c``, ``open_slots`` and ``fetch_coset``): ``slots``
    slots of ``unit`` sets of the packed function, the rest waiting in
    page-locked host memory, and two volumes at the image's size for each
    coefficient.  ``unit`` 2 with ``storage`` 2 is its pair kernels with a
    bfloat16 function."""
    entries = rank * (rank + 1) // 2
    v = math.prod(spatial)
    function = slots * unit * entries * v * (storage if real else COMPLEX)
    return function + rank * 2 * COMPLEX * v


def accepted(held: int, reference: int, budget: int) -> bool:
    """The rule a generated schedule must meet to be a default (Matteo,
    2026-12-23: memory first, as bartorch's handmade kernels are): it holds
    no more than bartorch's schedule for the same problem, or what it holds
    beyond that is free within the budget, which already leaves the
    headroom alone.  That it is correct and faster is measured, not
    counted here."""
    return held <= reference or held <= budget


#: Page-locked host memory to the card, bytes a second, until a machine's
#: own is measured (``tests/bench_lines.py`` prints it): PCIe 3.0 x16 moves
#: about 12 GB/s, a laptop card on x8 half of that.
HOST_TO_CARD = 6.0e9


def hidden(unit_bytes: int, compute_seconds: float, bandwidth: float = HOST_TO_CARD):
    """Whether a unit's crossing hides behind the work on the unit before
    it (two slots, the next unit crossing on a second stream, all coils
    applied to a unit once it is there), and the seconds it adds where it
    does not."""
    crossing = unit_bytes / bandwidth
    return crossing <= compute_seconds, max(0.0, crossing - compute_seconds)


def smallest_hidden(
    function_bytes: int,
    compute_seconds: float,
    units=(8, 4, 2, 1),
    bandwidth: float = HOST_TO_CARD,
) -> int:
    """Into how many units a function is cut: the most (the smallest
    footprint) whose crossing still hides behind a unit's share of the
    work, else the fewest crossings' worth of waiting.  Memory first: a
    larger unit is taken only when the smaller one would cost time."""
    for count in units:
        ok, _ = hidden(function_bytes // count, compute_seconds / count, bandwidth)
        if ok:
            return count
    return min(
        units,
        key=lambda c: c
        * hidden(function_bytes // c, compute_seconds / c, bandwidth)[1],
    )


#: The most a volume between the passes of a flat image may hold for a thread
#: to keep it to itself (MRLANG_LINES_OWN in lines.cuh).
OWN = 5 * 512 * 1024


def turned(
    places: int, plane: tuple[int, ...], coils: int, count: int, applications: int
) -> bool:
    """Whether a solve gains from having ``places`` flat problems in front
    of a volume (``_layout.py``): the planes of all its coefficients fit the
    cache of a core, there is work for every core, and the applications make up
    for turning the maps over once and the image there and back.

    Measured on 4 cores, for a voxel of a coil: one application takes 6 ns as
    a volume and 2 as planes (192^3 with 8 coils; 7 and 2.2 at 256^3 with 4),
    and turning a volume over 4 to 5.
    """
    threads = torch.get_num_threads()
    if min(plane) < 2 or COMPLEX * math.prod(plane) * count > OWN:
        return False
    if threads > 1 and 3 * places < 2 * threads * -(-places // threads):
        return False
    each, gain = 5.0, 4.0
    return applications * gain * coils * count > each * (coils + 3 * count)


def scattered(count: int, copy: int, budget: int, inside: bool) -> bool:
    """Whether coil maps that such a solve wants in another order are gathered
    a few places at a time from where they lie, and not copied.

    Gathering takes about 2 ns more for a voxel of a coil in every product (4
    cores, 256^3 with 4 coils and 192^3 with 8), against 5 for each of ``count``
    coefficients in a whole iteration.  So it is right where it is lost beside
    them, where the products of a place follow one another (``inside``) and
    share it, or where a copy would take more than half of the budget.
    """
    return inside or 2.0 <= 0.1 * 5.0 * count or 2 * copy > budget


#: Nanoseconds a point of a line transform takes on one core inside a kernel's
#: panel, beside the passes' own work: a base and a price for each prime factor.
#: Fitted to oneMKL at 250 even lengths up to 2304 (Xeon, AVX-512), 9 % off on
#: average.
LINE = {3: 0.07, 5: 0.10, 7: 0.07, 11: 0.16, 13: 0.17}
LINE_BASE, LINE_FEW_TWOS, LINE_OTHER = 0.78, 0.06, 0.8
#: Lengths oneMKL is much slower at than their factors say, measured four times:
#: 768 takes 2.10 ns a point, 784 only 0.87.
SLOW = {768: 2.1, 1536: 2.2, 1944: 1.9, 2028: 2.0, 2184: 1.9, 2288: 3.9, 2304: 1.5}


def line(n: int, library: str = "torch") -> float:
    """What a point of a transform of length ``n`` costs on the CPU, in ns.  A
    prime factor above 13 makes it several times as long (Bluestein)."""
    if library in ("torch", "mkl") and n in SLOW:
        return SLOW[n]
    twos = 0
    while n % 2 == 0:
        n, twos = n // 2, twos + 1
    cost = LINE_BASE + LINE_FEW_TWOS * max(0, 4 - twos)
    for p, more in LINE.items():
        while n % p == 0:
            n, cost = n // p, cost + more
    return cost if n == 1 else 6.0


def zero_filled(n: int, library: str = "torch") -> int:
    """The length an axis of ``n`` is zero-filled to on the CPU for a
    convolution, at least ``2 n - 1``: the cheapest one, and twice the axis
    where that is within a tenth of it, as its function can be made by parity."""

    def cost(p: int) -> float:
        return p * (line(p, library) + LINE_OTHER)

    best = min(range(2 * n, 2 * n + max(n // 2, 16) + 1, 2), key=cost)
    return 2 * n if cost(2 * n) <= 1.1 * cost(best) else best


def convolved(
    spatial: tuple[int, ...],
    whole: tuple[bool, ...],
    library: str = "torch",
    lengths: tuple[int, ...] | None = None,
) -> float:
    """Nanoseconds of one core for a convolution of one image of one coil:
    with ``lengths``, the zero-filled passes, each shared by all frequencies;
    without, a frequency set after the other at the image's own size."""
    v = math.prod(spatial)
    if lengths is None:
        work = sum(line(n, library) + LINE_OTHER for n in spatial)
        return 2 * v * work * 2 ** sum(not w for w in whole)
    total, sizes = 0.0, list(spatial)
    for a, p in enumerate(lengths):
        sizes[a] = p
        total += 2 * math.prod(sizes) * (line(p, library) + LINE_OTHER)
    return total
