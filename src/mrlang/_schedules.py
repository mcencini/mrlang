"""Which schedule the normal operator of samples off the grid takes on a card.

The interface of runtime/common/schedules.h, which lists the ways a convolution
can run, predicts the time and the memory of each, and holds the rule: what needs
more than half of the memory budget is out, the fastest of the others is taken, and
among those within a twentieth of it the leanest.  Where nothing fits, the leanest.
On the CPU the choice is ``_cost.convolved``'s, which knows the transform library's
slow lengths.
"""

from __future__ import annotations

import dataclasses

from ._call import extension
from ._choices import _numbers

#: Of the budget, what a schedule may hold for one coil: maps, images and a
#: solver's vectors need room too.
SHARE = 0.5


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


#: ``Way`` of schedules.h.
_WAYS = {"sets": 1, "grid": 2, "pairs": 4, "octet": 8, "lines": 16}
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
    fast=lambda splits, parts=0: False,
    parts: tuple[int, ...] = (),
    slots: tuple[int, ...] = (2, 1),
    octet_grid=None,
    on_host_from: int = 16 << 20,
    together: int = 16 << 20,
) -> list[Schedule]:
    """The schedules in ``has`` with their time and memory on a machine ``m``.

    ``long``: the lengths the axes are zero-filled to.  ``fast(splits, parts)``:
    whether the kernels with the vendor's transform inside take that form.
    ``parts``: the numbers of units more than two that the frequencies along the
    first axis may be dealt out to, in turn.  ``slots``: of how many units of a
    function in host memory the card may hold at a time."""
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
        tuple((k, fast(1, k)) for k in parts) if lines else (),
        tuple(slots),
        tuple(octet_grid or ()),
        on_host_from,
        together,
    )
    return [Schedule(_NAMES[way], *of) for way, *of in made]


def best(schedules: list[Schedule], budget: int) -> Schedule:
    """The one the rule takes with so many bytes to plan with."""
    each = tuple((s.seconds, s.held) for s in schedules)
    return schedules[extension().best_schedule(each, SHARE * budget)]


def table(schedules: list[Schedule], taken: Schedule) -> list[str]:
    """One line for each, cheapest first, the one that was taken marked."""
    return [
        f"{'*' if s == taken else ' '} {s.label:<18} {1e3 * s.seconds:9.2f} ms "
        f"{s.held / 2**20:9.1f} MiB"
        for s in sorted(schedules, key=lambda s: s.seconds)
    ]
