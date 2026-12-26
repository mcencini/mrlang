"""A search over whole numbers, for objectives no descent fits: how many
echoes, how many dummy pulses, which echo is the centre.

``compass`` is compass search (coordinate search with a step that halves;
Kolda, Lewis and Torczon, "Optimization by direct search", SIAM Review
45:385, 2003) on the lattice of whole numbers, written from the paper.  A
small lattice is walked whole instead, so the answer there is the best there
is.  The objective is the caller's and can be anything: for
``mr.design.tune`` each evaluation is a whole descent by ``mr.adam`` over the
other unknowns.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple


class Compassed(NamedTuple):
    """What :func:`compass` returns."""

    #: The best whole numbers found.
    point: tuple[int, ...]
    #: The cost there.
    cost: float
    #: How many points were evaluated.
    evaluations: int
    #: Whether every point within the bounds was evaluated.
    exhaustive: bool


def compass(
    cost: Callable,
    start: Sequence[int],
    low: Sequence[int],
    high: Sequence[int],
    *,
    evaluations: int = 64,
) -> Compassed:
    """Minimize ``cost(x)`` over tuples of whole numbers ``x`` with
    ``low <= x <= high``, from ``start``.

    ``cost`` returns one real number; infinity marks a point that is not
    allowed.  Where the bounds hold at most ``evaluations`` points, all are
    evaluated, nearest to ``start`` first, and the result is the best there
    is.  Otherwise every unknown in turn is moved up and down by its step, a
    quarter of its range at first; a lower cost is taken at once, and when no
    move lowers it the steps halve, until no neighbour one step away is
    better or ``evaluations`` points were evaluated.  That is a point no
    single unknown improves: the best one where the unknowns act on the cost
    one by one, not always where only moving two together helps.

    No point is evaluated twice, and the result is never worse than
    ``start``.
    """
    start, low, high = (tuple(int(v) for v in values) for values in (start, low, high))
    if not (len(start) == len(low) == len(high)) or not start:
        raise ValueError("start, low and high name the same unknowns, one at least")
    if any(not (a <= x <= b) for x, a, b in zip(start, low, high, strict=True)):
        raise ValueError("start lies within low and high, and low under high")
    if evaluations < 1:
        raise ValueError("evaluations is at least 1")

    known: dict[tuple[int, ...], float] = {}

    def at(point):
        if point not in known:
            known[point] = float(cost(point))
        return known[point]

    best, lowest = start, at(start)
    points = math.prod(b - a + 1 for a, b in zip(low, high, strict=True))
    if points <= evaluations:
        ranges = [range(a, b + 1) for a, b in zip(low, high, strict=True)]

        def away(point):
            return sum(abs(x - s) for x, s in zip(point, start, strict=True))

        for point in sorted(itertools.product(*ranges), key=away):
            if at(point) < lowest:
                best, lowest = point, known[point]
        return Compassed(best, lowest, len(known), True)

    steps = [max(1, (b - a) // 4) for a, b in zip(low, high, strict=True)]
    while len(known) < evaluations:
        lowered = False
        for index, sign in itertools.product(range(len(start)), (1, -1)):
            moved = best[index] + sign * steps[index]
            moved = min(max(moved, low[index]), high[index])
            point = best[:index] + (moved,) + best[index + 1 :]
            if point in known or len(known) >= evaluations:
                continue
            if at(point) < lowest:
                best, lowest, lowered = point, known[point], True
        if not lowered:
            if all(step == 1 for step in steps):
                break
            steps = [max(1, step // 2) for step in steps]
    return Compassed(best, lowest, len(known), False)
