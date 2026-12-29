"""Audit one schedule search per JSON line.

Run python bench/schedule_regret.py < runs.jsonl
Example (join onto a single line):
{"case":"example","generated":["a","b"],"shipped":["a","b"],
"shortlist":["b"],"selected":"b","evaluation_ms":{"a":[4,4],"b":[5,5]},
"reference_ms":[6,6]}

The producer must fix workload, target, toolchain, precision and memory budget
per record and list *all* eligible generated candidates, including untimed ones.
Exclude incorrect or infeasible schedules before forming these nested sets.
Use independent evaluation samples, never the trials that picked the winner.
The optional reference is measured under the same conditions. Negative generation
loss means the generated code wins. Each later loss is relative to the preceding
stage. Ratios multiply. Missing timings suppress only comparisons that need them.
Even complete coverage refers to the declared search, not all legal schedules.
"""

import json
import math
import statistics
import sys


def _median(samples):
    if not isinstance(samples, list) or not samples:
        raise ValueError("expected a nonempty array of evaluation times")
    for value in samples:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("evaluation times must be finite positive numbers")
    return statistics.median(samples)


def _members(values):
    if not isinstance(values, list) or not values:
        raise ValueError("each stage needs a nonempty list of schedule IDs")
    if any(not isinstance(key, str) or not key.strip() for key in values):
        raise ValueError("expected nonempty string schedule IDs")
    if len(set(values)) != len(values):
        raise ValueError("duplicate schedule ID")
    return set(values)


def _loss(after, before):
    if after is None or before is None:
        return None
    return after / before - 1


def audit(record):
    """Return fractional losses and missing schedule IDs for one declared search."""
    stages = [_members(record[name]) for name in ("generated", "shipped", "shortlist")]
    stages.append(_members([record["selected"]]))
    if any(not b <= a for a, b in zip(stages[:-1], stages[1:], strict=True)):
        raise ValueError("schedule sets must be nested through selection")
    times = record["evaluation_ms"]
    if not isinstance(times, dict) or not times.keys() <= stages[0]:
        raise ValueError("expected evaluation times keyed by generated schedule ID")
    medians = {key: _median(samples) for key, samples in times.items()}
    reference = _median(record["reference_ms"]) if "reference_ms" in record else None

    def best(ids):
        if ids - medians.keys():
            return None
        return min(medians[key] for key in ids)

    generated, shipped, shortlist, selected = map(best, stages)
    return {
        "case": record["case"],
        "missing": sorted(stages[0] - medians.keys()),
        "best_generated_ms": generated,
        "best_shipped_ms": shipped,
        "best_shortlist_ms": shortlist,
        "selected_ms": selected,
        "generation_vs_reference": _loss(generated, reference),
        "portfolio_loss": _loss(shipped, generated),
        "ranking_loss": _loss(shortlist, shipped),
        "selection_loss": _loss(selected, shortlist),
        "selected_vs_reference": _loss(selected, reference),
    }


if __name__ == "__main__":
    for number, line in enumerate(sys.stdin, 1):
        try:
            print(json.dumps(audit(json.loads(line)), allow_nan=False))
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            sys.exit(f"line {number}: {error}")
