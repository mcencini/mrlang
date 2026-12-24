"""What the parts of a schedule cost, counted, not timed: the bytes a convolution
holds, the lengths worth zero-filling to, when it pays to turn or to scatter an
image.  Which schedule and which kernel run is chosen from the seconds that
``_choices.py`` and ``_schedules.py`` predict.
"""

from __future__ import annotations

import math
import os

import torch

COMPLEX = 8  # bytes of a complex64 value
REAL = 4


def between(spatial: tuple[int, ...], lengths: tuple[int, ...], host=False) -> int:
    """Bytes a line kernel keeps between its passes for one volume: the volume
    after the pass along the first axis that is zero-filled and, with three of
    them, a quarter of the one after the second (the inner passes go a slab of
    the first axis at a time: lines.cuh, ``slabs()``, four)."""
    longer = [a for a, (n, p) in enumerate(zip(spatial, lengths, strict=True)) if p > n]
    held = math.prod(spatial)
    if longer:
        held = held // spatial[longer[0]] * lengths[longer[0]]
    if len(longer) == 3 and not host:
        held += held // spatial[longer[1]] * lengths[longer[1]] // 4
    return COMPLEX * held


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
    return function + rank * between(spatial, lengths, host)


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


def shortened(device, together: bool = True, one_pass: bool = False) -> bool:
    """Whether a regular pattern takes short transforms (``_lattice.py``);
    ``together``: both axes fold at once; ``one_pass``: the card has the kernel
    that does all of it in one pass (runtime/cuda/lines/fold.cuh).

    Measured with 12 coils, normal operator, whole transforms to short ones.  4
    cores, ms and MiB added: 32 x 432 x 496 with every 8th line 595 and 314 to 129
    and 104, 40 x 270 x 310 with every 6th 387 and 127 to 59 and 0, 90 x 128 x 128
    with every 6th 69 and 56 to 46 and 63.  A40, ms and MiB on the card: 29.1 and
    1196 to 12.2 and 1170, 15.3 and 1112 to 6.8 and 750; but where the axes fold
    one after the other 4.3 to 10.1 (90 x 128 x 128) and 0.40 to 0.47 (5 x 136 x
    156): more passes over the coils than the line kernels of the whole transforms
    make.  Those timings are of the plain kernels; the one pass reads the image
    and every map once.  ``MRLANG_SHORT`` = 0 or 1 decides for all.
    """
    asked = os.environ.get("MRLANG_SHORT")
    if asked in ("0", "1"):
        return asked == "1"
    return device.type == "cpu" or together or one_pass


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


#: The same for DUCC0, whose price follows the arithmetic: a base, a price for
#: each prime factor up to 13, and one for a larger one by its size, as it has a
#: general butterfly for those where oneMKL turns to Bluestein.  Fitted to 60
#: lengths up to 1536 on AMD EPYC 7763 and 9V74, one core and four, 5 % off in
#: the median and 14 % for nine in ten (with oneMKL's prices 12 % and 200 %).
BUILT_IN = {2: 0.11, 3: 0.22, 5: 0.29, 7: 0.37, 11: 0.46, 13: 0.84}
BUILT_IN_BASE, BUILT_IN_LARGE = 0.64, 0.056


def _built_in(n: int) -> float:
    cost = BUILT_IN_BASE
    for p, more in BUILT_IN.items():
        while n % p == 0:
            n, cost = n // p, cost + more
    return cost + (BUILT_IN_LARGE * n if n > 1 else 0.0)


def line(n: int, library: str = "torch") -> float:
    """What a point of a transform of length ``n`` costs on the CPU, in ns.  A
    prime factor above 13 makes it several times as long in oneMKL."""
    if library == "built-in":
        return _built_in(n)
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
