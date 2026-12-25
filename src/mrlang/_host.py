"""What an operator does on a processor and how long that takes, the host's side
of ``_counts.py``: the interface of runtime/common/host.h, where the formula is,
and the questions a processor is asked (``measured``).
"""

from __future__ import annotations

import ctypes
import math
import mmap
import platform
import statistics
from typing import NamedTuple

import torch

from . import _cost, _counts
from ._call import extension
from ._counts import COMPLEX

ALONG, ACROSS, WITHIN = 0, 1, 2
#: ``MRLANG_LINES_OWN`` of lines.cuh.
OWN = 5 * 512 * 1024


class Trip(NamedTuple):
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


class Processor(NamedTuple):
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

    def rate(self, far: float, busy: int) -> float:
        """Bytes a second from what was last touched ``far`` bytes ago, with
        ``busy`` threads at work."""
        return extension().host_rate(self, far, busy)


def kept(known: dict) -> Processor:
    """A ``Processor`` from a file, which knows no tuples."""

    def curve(table):
        return tuple((float(size), float(rate)) for size, rate in table)

    m = Processor(**{k: v for k, v in known.items() if k in Processor._fields})
    return m._replace(moving=curve(m.moving), moving_alone=curve(m.moving_alone))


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
    return near._replace(
        along=near.along * more,
        across=near.across * more,
        within=near.within * more,
        threads=threads,
        library=library,
        wide=platform.machine().lower() not in ("arm64", "aarch64"),
    )


def seconds(trips: list[Trip], m: Processor, reached: dict[str, float]) -> float:
    """The time the trips take.  ``reached``: how many times what a probe takes the
    same takes in real operators, what a product takes, and a number turned over in
    units of a transform's work (``_choices.REACHED``)."""
    return extension().host_seconds(tuple(trips), m, _numbers(reached))


#: The order of ``Reached`` in host.h.
_NAMES = ("moving", "along", "across", "within", "mixed", "paired")
_NAMES += ("turned", "region", "fresh", "huge")


def _numbers(reached: dict[str, float]) -> tuple[float, ...]:
    return tuple(reached[name] for name in _NAMES)


def predicted(op, way: str, m: Processor, reached: dict[str, float]) -> float:
    """The seconds an operator takes by one of its kernels."""
    return _counts.counted(op).on_host(_counts.way(op, way), m, _numbers(reached))


def plain(op, threads: int) -> list[Trip]:
    """The trips of the plain kernel: each loop over all there is, each
    transform over all images."""
    return [Trip(*t) for t in _counts.counted(op).trips(0, threads)]


def lines(op, threads: int) -> list[Trip]:
    """The trips of the generated line kernel (lines.cuh, the host's side)."""
    return [Trip(*t) for t in _counts.counted(op).trips(1, threads)]


def coils_at_once(each: int, coils: int, threads: int | None = None) -> int:
    """How many coils a call of a compiled kernel takes, of which each passes
    through ``each`` bytes (``_stream.choose``)."""
    from . import _stream

    threads = threads or torch.get_num_threads()
    of = _stream.WHOLE_UP_TO, _stream.SLAB_TARGET
    return extension().coils_at_once(each, coils, threads, *of)


def groups(coils: int, some: int) -> list[tuple[int, int]]:
    """How many calls take how many coils, ``some`` at a time."""
    return list(extension().groups(coils, some))
