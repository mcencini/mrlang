"""Which schedule the normal operator of samples off the grid takes on a card.

``A^H A`` is a convolution, and there are many ways to run one: a frequency set
after the other, all of them on the zero-filled grid with the passes they share,
that grid in 2, 4 or 8 units, bartorch's pair and octet kernels by hand, the
doubled grid with library transforms.  They differ in time and in what they hold
on the card.  For each this module counts

- the seconds, from the passes of the product that would run (``_counts.py``)
  and the machine's speeds (``_choices.py``), a function kept in host memory
  crossing behind the work or in front of it,
- the bytes on the card for one coil: the part of the function that is there,
  and the volumes between the passes.

The rule: what holds more than half of the memory budget is out, the fastest of
the others is taken, and among those within a twentieth of it the leanest.  Where
nothing fits, the leanest.  On the CPU the choice is ``_cost.convolved``'s, which
knows the transform library's slow lengths.

The schedules follow bartorch: ``src/csrc/substitute/nufft_finufft.c`` for the
sets, their function in host memory and the slots, ``src/csrc/ops/paired.cu`` and
``octet.cu`` for the shared passes.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import torch

from . import _cost, _counts

#: Of the budget, what a schedule may hold for one coil: maps, images and a
#: solver's vectors need room too.
SHARE = 0.5
#: A leaner schedule is worth this much time.
SLOWER = 1.05


@dataclasses.dataclass(frozen=True)
class Schedule:
    name: str  # as ``NUFFT(toeplitz=)`` calls it
    seconds: float  # all coils
    held: int  # bytes on the card for one coil
    splits: int = 0  # axes taken by parity: 2^splits units
    slots: int = 0  # units on the card at a time; 0: the whole function is
    parts: int = 0  # of the first axis instead, more than two: as many units

    @property
    def label(self) -> str:
        name = f"{self.name}/{2**self.splits}" if self.splits else self.name
        if self.parts:
            name = f"{self.name}/z{self.parts}"
        return f"{name}, one slot" if self.slots == 1 else name


def convolution(
    coils: int, rank: int, small, long, splits=0, storage=torch.float32, array=None
):
    """The product a convolution is: maps, a ramp for the axes taken by parity,
    zero-filling from ``small`` to ``long``, transform, function, and back.  Its
    arrays are one number spread over their shapes, as it is counted and not run,
    unless ``array(shape, dtype, device)`` gives others."""
    from ._linop import FFT, Coils, Diagonal, Mix, Pad, _Compose

    def spread(shape, dtype):
        if array is not None:
            return array(shape, dtype, torch.device("cpu"))
        return torch.ones((), dtype=dtype).expand(tuple(shape))

    lead = (coils, rank) if rank > 1 else (coils,)
    image, big = (*lead, *small), (*lead, *long)
    maps = (coils, *(1 for _ in lead[1:]), *small)
    first = [Coils(spread(maps, torch.complex64), image[1:])]
    if splits:  # half a frequency further along those axes
        ramp = small[-2:] if len(small) > 2 else small[-1:]
        first.append(Diagonal(spread(ramp, torch.complex64), image))
    if big != image:
        first.append(Pad(image, big, corner=True))
    first.append(FFT(big, axes=tuple(range(len(lead), len(big))), centred=False))
    if rank > 1:
        entries = rank * (rank + 1) // 2
        middle = Mix(spread((entries, *long), storage), big, axis=1, packed=True)
    else:
        middle = Diagonal(spread(long, storage), big)
    return _Compose([*(f.H for f in first), middle, *reversed(first)])


@functools.lru_cache(maxsize=512)
def _passes(count: str, *of) -> list:
    return getattr(_counts, count)(convolution(*of))


def _seconds(count: str, m, *of) -> float:
    from ._choices import seconds

    return seconds(_passes(count, *of), m)


def crossed(work: float, unit: int, units: int, slots: int, m) -> float:
    """The time of ``units`` turns, for each of which ``unit`` bytes come from
    host memory and ``work`` seconds go by: with two slots the next unit crosses
    meanwhile, with one it waits for the last reader of the one before."""
    crossing = unit / m.crossing
    if slots > 1:
        return units * max(work, crossing)
    return units * (work + max(0.0, crossing - WAITS * work))


#: The part of a turn in which the function is not read (the passes along the
#: outer axes), and may cross into the only slot there is.  A40, pairs, 256^3,
#: rank 4: 404 ms with one slot, 357 with two, 12 ms a crossing of 27.
WAITS = 0.17


def found(
    m,
    coils: int,
    rank: int,
    spatial: tuple[int, ...],
    long: tuple[int, ...],
    *,
    whole=(),
    storage: int = 4,
    real: bool = True,
    has=("sets", "grid", "lines"),
    fast=lambda splits: False,
    parts: tuple[int, ...] = (),
    slots=lambda unit: (2, 1),
    octet_grid=None,
    on_host_from: int = 16 << 20,
    together: int = 16 << 20,
) -> list[Schedule]:
    """The schedules in ``has`` with their time and memory on a machine ``m``.

    ``long``: the lengths the axes are zero-filled to.  ``fast(splits)``: whether
    the kernels with the vendor's transform inside take that form.  ``parts``: the
    numbers of units more than two that the frequencies along the first axis may be
    dealt out to, in turn: a unit is a grid shorter than the image there, which the
    image wraps around, and the passes along the other two axes are still shared by
    all it holds.  In four units each frequency is gone through once, where four
    units by the parity of two axes transform twice along the first.  ``slots``: of
    how many units of a function in host memory the card may hold at a time."""
    d, v = len(spatial), math.prod(spatial)
    whole = tuple(whole) or (False,) * d
    entries = rank * (rank + 1) // 2
    kind = torch.bfloat16 if storage == 2 else torch.float32
    whole_kind, number = (torch.float32, 4) if real else (torch.complex64, 8)
    quick = dataclasses.replace(m, lines=m.fast)
    out = []

    def lines(shape, splits, machine, storage=kind):
        """Seconds of one unit for all coils: a coil at a time in 3-D."""
        one = 1 if d == 3 else coils
        of = one, rank, spatial, shape, splits, storage
        return coils // one * _seconds("lines", machine, *of)

    def streamed(name, each, unit, units, beside, splits=0, parts=0):
        for n in slots(unit):
            took = crossed(each, unit, units, n, m)
            out.append(Schedule(name, took, n * unit + beside, splits, n, parts))

    def volumes(shape):
        return rank * _cost.between(spatial, shape)

    if "sets" in has:
        # Coils in slabs that stay small (``_stream.SLAB_TARGET``).
        some = min(coils, max(1, together // (8 * rank * v)))
        of = some, rank, spatial, spatial, not all(whole), whole_kind
        each = coils / some * _seconds("plain", m, *of)
        count = 2 ** (d - sum(whole))
        unit = number * entries * v
        if count > 1 and count * unit > on_host_from:
            streamed("sets", each, unit, count, 16 * rank * v * some)
        else:
            held = count * unit + 16 * rank * v * some
            out.append(Schedule("sets", count * each, held))
    if "grid" in has:
        big = tuple(n if w else 2 * n for n, w in zip(spatial, whole, strict=True))
        b = math.prod(big)
        some = min(coils, max(1, together // (8 * rank * b)))
        of = some, rank, spatial, big, 0, whole_kind
        took = coils / some * _seconds("plain", m, *of)
        out.append(Schedule("grid", took, number * entries * b + 16 * rank * b * some))
    if "pairs" in has:
        shape = (*spatial[:-1], 2 * spatial[-1])
        unit = 2 * storage * entries * v
        each = lines(shape, 2, quick)
        if 4 * 8 * entries * v > on_host_from:
            streamed("pairs", each, unit, 4, volumes(shape))
        else:
            out.append(Schedule("pairs", 4 * each, 4 * unit + volumes(shape)))
    if "octet" in has and octet_grid:
        took = lines(octet_grid, 0, quick, torch.float32)
        held = 4 * math.prod(octet_grid) + 8 * octet_grid[0] * spatial[2] * (
            spatial[1] + octet_grid[1]
        )
        out.append(Schedule("octet", took, held))
    if "lines" in has:
        for splits in range(1 if any(whole) else d + 1):
            shape = tuple(
                n if a < splits else p
                for a, (n, p) in enumerate(zip(spatial, long, strict=True))
            )
            unit = storage * entries * math.prod(shape)
            each = lines(shape, splits, quick if fast(splits) else m)
            if splits:
                streamed("lines", each, unit, 2**splits, volumes(shape), splits)
            else:
                out.append(Schedule("lines", each, unit + volumes(shape)))
        for k in parts:
            shape = (2 * spatial[0] // k, *long[1:])
            unit = storage * entries * math.prod(shape)
            each = lines(shape, 1, m)
            streamed("lines", each, unit, k, volumes(shape), 1, k)
    return out


def best(schedules: list[Schedule], budget: int) -> Schedule:
    fits = [s for s in schedules if s.held <= SHARE * budget]
    if not fits:
        return min(schedules, key=lambda s: s.held)
    least = min(s.seconds for s in fits)
    return min((s for s in fits if s.seconds <= SLOWER * least), key=lambda s: s.held)


def table(schedules: list[Schedule], taken: Schedule) -> list[str]:
    """One line for each, cheapest first, the one that was taken marked."""
    return [
        f"{'*' if s == taken else ' '} {s.label:<18} {1e3 * s.seconds:9.2f} ms "
        f"{s.held / 2**20:9.1f} MiB"
        for s in sorted(schedules, key=lambda s: s.seconds)
    ]
