"""Explore structural ties and sensitivity to group residency offline.

Run python -m bench.schedule_features. All timings below are retrospective.
No measured time enters a score. The sweep is not a fitted machine model.
"""

import json
from itertools import combinations

from bench.schedule_resources import integer


def unbatched_lines(kinds, planes):
    """Count LINE stages outside plane batching in a single pass group.

    This is a structural witness for separately traversing an array, not
    a launch count, cache miss estimate, or evidence that batching is legal.
    """
    if not kinds or not isinstance(planes, bool) or None in kinds:
        return None
    return 0 if planes else kinds.count("LINE")


def crossover(before, after, alpha):
    """Fractional traffic reduction needed to tie at a given residency elasticity.

    Assume cost proportional to logical bytes / resident_groups**alpha for
    the affected work. Zero ignores residency, one assumes linear scaling.
    Use comparable resource scopes. A group count for one pass cannot price
    a whole operator. Thread count and per-group work may also change.
    """
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
        raise ValueError("expected an elasticity between zero and one")
    if before is None or after is None:
        return None
    if any(not integer(n) or n <= 0 for n in (before, after)):
        raise ValueError("expected positive group counts")
    return 1 - (after / before) ** alpha


def reuse_bound(repeats, common_bytes, distinct_bytes):
    """Upper bound on fractional logical savings from sharing one input.

    Each use reads a common value and its own distinct operand. Charge one
    common load instead of repeats. Ignoring all unchanged traffic (stores,
    table reads, etc.) deliberately overstates the possible reduction.
    """
    if None in (repeats, common_bytes, distinct_bytes):
        return None
    if not all(integer(n) for n in (repeats, common_bytes, distinct_bytes)):
        raise ValueError("expected integer reuse count and byte counts")
    if repeats < 1 or common_bytes < 1 or distinct_bytes < 0:
        raise ValueError("invalid reuse count or byte counts")
    return (repeats - 1) * common_bytes / (repeats * (common_bytes + distinct_bytes))


def _pairs(costs, times):
    counts = dict(agree=0, disagree=0, tied=0)
    for (x, t), (y, u) in combinations(zip(costs, times, strict=True), 2):
        if x == y or t == u:
            counts["tied"] += 1
        elif (x < y) == (t < u):
            counts["agree"] += 1
        else:
            counts["disagree"] += 1
    return counts


def witnesses():
    """A40 evidence from #412 section 1 and PR comments cited below."""
    # #402 at 594c8d24, with #412's planner probe at 347547b8. Different
    # masks, not competing plans of the same operator. Do not rank near ties.
    times = (10.46, 10.02, 10.54, 19.75)
    moved = [7040] * 4  # MiB counted by compose::moved
    groups = [
        (["SIDE", "TURN", "SIDE"], False),
        (["LINE", "INNER", "LINE"], True),
        (["LINE", "INNER", "LINE"], True),
        (["LINE", "ROUND", "LINE"], False),
    ]
    features = [unbatched_lines(kinds, planes) for kinds, planes in groups]

    # #372 comment 8173832592 at fe86a3be, one launch each. The PR's
    # logical baseline is 320 B/voxel. With 8 coils, summing locally
    # removes seven complex64 read/write pairs. Retaining the input
    # removes another seven reads. These are estimates, not DRAM counters.
    traffic = (320, 320 - 2 * 7 * 8, 320 - 3 * 7 * 8)
    resident = (4, 2, 2)
    measured = (10.75, 8.07, 7.03)
    sweep = []
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        scores = [b / g**alpha for b, g in zip(traffic, resident, strict=True)]
        # #375 comment 8174319611 at 1da93494. Resource change refers
        # only to the affected pass. No comparable byte estimate reported.
        sweep.append(
            {
                "alpha": alpha,
                "372_pairs": _pairs(scores, measured),
                "372_required_saving": crossover(4, 2, alpha),
                "375_forward_required_saving": crossover(7, 2, alpha),
                "375_adjoint_required_saving": crossover(7, 3, alpha),
            }
        )
    structural = list(zip(moved, features, strict=True))
    lines = ["LINE", "INNER", "LINE"]
    off_on = [unbatched_lines(lines, flag) for flag in (False, True)]
    # #372 benchmark table (distinct from the trace above). Check how
    # often the byte ordering survives a change in size at fixed coil count.
    by_size = {
        128: [1.56, 1.06, 0.91],
        192: [4.46, 3.32, 3.74],
        256: [10.75, 8.11, 7.19],
    }
    cheapest = traffic.index(min(traffic))
    return {
        "372_traffic_only_loss": {
            n: row[cheapest] / min(row) - 1 for n, row in by_size.items()
        },
        "402_moved": _pairs(moved, times),
        "402_moved_then_unbatched": _pairs(structural, times),
        # #371 comment 8173832356, same library, planes off vs on.
        "371_launches": [48, 1],
        "371_ms": [19.0, 9.99],
        "371_unbatched": _pairs(off_on, [19.0, 9.99]),
        "375_forward_ms": [7.84, 9.81],
        "375_adjoint_ms": [6.25, 9.28],
        # #375 at 1da93494, any.cuh: Shelf replaces the image read
        # inside load_by. The weight remains outside the shelf. Compare
        # two hypothetical map widths, without guessing the actual one.
        "375_forward_max_saving_by_map_bytes": {
            width: reuse_bound(8, 8, width) for width in (4, 8)
        },
        "375_traffic_saving": None,
        "sweep": sweep,
    }


if __name__ == "__main__":
    print(json.dumps(witnesses(), indent=2))
