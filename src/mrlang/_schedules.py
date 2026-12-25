"""Which schedule the normal operator of samples off the grid takes on a card.

The interface of runtime/common/schedules.h, which lists the ways a convolution
can run, predicts the time and the memory of each, and holds the rule: of those that
leave a solver what it needs the fastest is taken, and among those within a twentieth
of it the leanest.  Where nothing fits, the leanest.
On the CPU the choice is ``_cost.convolved``'s, which knows the transform library's
slow lengths.
"""

from __future__ import annotations

import dataclasses

from ._call import extension
from ._choices import _numbers


@dataclasses.dataclass(frozen=True)
class Schedule:
    name: str  # as ``NUFFT(toeplitz=)`` calls it
    seconds: float  # all coils
    held: int  # bytes on the card for one coil
    splits: int = 0  # axes taken by parity: 2^splits units
    slots: int = 0  # units on the card at a time; 0: the whole function is
    #: More than one of them only while a solver has the card alone.
    lent: bool = dataclasses.field(default=False, compare=False)

    @property
    def label(self) -> str:
        name = f"{self.name}/{2**self.splits}" if self.splits else self.name
        return f"{name}, one slot" if self.slots == 1 else name


#: ``Way`` of schedules.h.
_WAYS = {"sets": 1, "grid": 2, "pairs": 4, "octet": 8, "lines": 16, "gridded": 32}
_NAMES = {number: name for name, number in _WAYS.items()}


def crossed(work: float, unit: int, units: int, slots: int, m) -> float:
    """The time of ``units`` turns, for each of which ``unit`` bytes come from
    host memory and ``work`` seconds go by."""
    return extension().crossed(work, unit, units, slots, m.crossing)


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
    slots: tuple[int, ...] = (2, 1),
    octet_grid=None,
    on_host_from: int = 16 << 20,
    together: int = 16 << 20,
) -> list[Schedule]:
    """The schedules in ``has`` with their time and memory on a machine ``m``.

    ``long``: the lengths the axes are zero-filled to.  ``fast(splits)``: whether
    the kernels with the vendor's transform inside take that form.  ``slots``: of
    how many units of a function in host memory the card may hold at a time."""
    d = len(spatial)
    lines = "lines" in has
    made = extension().schedules(
        _numbers(m),
        coils,
        rank,
        tuple(spatial),
        tuple(long),
        tuple(whole) or (False,) * d,
        storage,
        real,
        sum(_WAYS[name] for name in {*has}),
        tuple(int(fast(k)) for k in range(d + 1)) if lines else (),
        tuple(slots),
        tuple(octet_grid or ()),
        on_host_from,
        together,
    )
    return [Schedule(_NAMES[way], *of) for way, *of in made]


def gridded(m, *of) -> Schedule:
    """No convolution, on a machine ``m``: every coefficient of every coil to its
    samples and back.  ``of``: coils, rank, the image's shape, samples of a coil,
    tolerance, upsampling."""
    return Schedule("gridded", *extension().gridded_on_card(_numbers(m), *of))


def best(schedules: list[Schedule], budget: int, rank: int, spatial) -> Schedule:
    """The one the rule takes with so many bytes to plan with, for images of ``rank``
    coefficients."""
    taken, lent = extension().best_schedule(
        tuple(_WAYS[s.name] for s in schedules),
        tuple(s.seconds for s in schedules),
        tuple(s.held for s in schedules),
        tuple(s.splits for s in schedules),
        tuple(s.slots for s in schedules),
        budget,
        rank,
        tuple(spatial),
    )
    return dataclasses.replace(schedules[taken], lent=lent)


def table(schedules: list[Schedule], taken: Schedule) -> list[str]:
    """One line for each, cheapest first, the one that was taken marked."""
    return [
        f"{'*' if s == taken else ' '} {s.label:<18} {1e3 * s.seconds:9.2f} ms "
        f"{s.held / 2**20:9.1f} MiB"
        for s in sorted(schedules, key=lambda s: s.seconds)
    ]
