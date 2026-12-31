"""Exhaustive small-space check of compose::beside (runtime/common/compose.h).

Scope: consecutive, indivisible reduction groups of otherwise identical, unweighted
outer-axis LINE passes. Each part reads a single input image and writes a single
output image. Input and output have separate storage. Given the groups *before*
beside, which ways of batching adjacent groups preserve the exact address stream
and serial accumulation order within each output?

Group identity is (first part, serial items, parallel times), as in compose::Group.
Plan names alone omit the addresses and cannot be evidence for this check.
No profitability, compiler availability or GPU performance assumptions.
"""

from itertools import product
from typing import NamedTuple

from bench.schedule_resources import integer


class Reduction(NamedTuple):
    output: int
    inputs: tuple[int, ...]
    adds: bool = False  # first write adds to an existing value, all later ones add


class Group(NamedTuple):
    first: int
    items: int
    times: int = 1


def _check(rows, most):
    if not integer(most) or most < 2:
        raise ValueError("expected capacity of at least two parts")
    if not 1 <= len(rows) <= 12:
        raise ValueError("supply 1 to 12 reductions for exhaustive enumeration")
    for r in rows:
        if not isinstance(r, Reduction) or not isinstance(r.adds, bool):
            raise ValueError("expected a reduction with a boolean initial add flag")
        if not 2 <= len(r.inputs) <= most:
            raise ValueError("each reduction needs at least two items and must fit")
        if not all(integer(x) and x >= 0 for x in (r.output, *r.inputs)):
            raise ValueError("image indices must be nonnegative integers")
        a, b = r.inputs[:2]
        if any(x != a + j * (b - a) for j, x in enumerate(r.inputs)):
            raise ValueError("input group already has a non-affine address sequence")


def _fits(batch, most):
    # Reconstruct the addresses available to Twice::item in
    # runtime/cuda/lines/any.cuh. Moving the origin to another output
    # leaves the stride between serial inputs unchanged.
    first = batch[0]
    width = len(first.inputs)
    if width * len(batch) > most:
        return False
    if len(batch) == 1:
        return True
    dx = batch[1].inputs[0] - first.inputs[0]
    dy = batch[1].output - first.output
    if not dy:  # two independent blocks would write the same output
        return False
    for i, row in enumerate(batch):
        if row.output != first.output + i * dy or row.adds != first.adds:
            return False
        if len(row.inputs) != width or any(
            row.inputs[j] != x + i * dx for j, x in enumerate(first.inputs)
        ):
            return False
    return True


def partitions(rows, most):
    """All legal contiguous launch partitions, including the serial fallback."""
    rows = tuple(rows)
    _check(rows, most)
    for cuts in product((False, True), repeat=len(rows) - 1):
        start = offset = 0
        groups = []
        for end, cut in enumerate((*cuts, True), 1):
            if not cut:
                continue
            batch = rows[start:end]
            if not _fits(batch, most):
                break
            group = Group(offset, len(batch[0].inputs), len(batch))
            groups.append(group)
            offset += group.items * group.times
            start = end
        else:
            yield tuple(groups)


def coverage(rows, most, observed):
    """Compare native Group sequences at one cap. Missing need not mean a bug.

    The producer may prefer a single partition. An unexpected sequence violates
    the declared model or the input projection, and warrants inspection.
    """
    legal = set(partitions(rows, most))
    seen = set()
    for plan in observed:
        groups = tuple(Group(*g) for g in plan)
        if not all(integer(x) for g in groups for x in g):
            raise ValueError("expected integer Group fields")
        seen.add(groups)
    return {
        "covered": sorted(legal & seen),
        "missing": sorted(legal - seen),
        "unexpected": sorted(seen - legal),
    }
