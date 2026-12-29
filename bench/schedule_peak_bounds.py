"""Sensitivity of the #440 development export to whole-MiB rounding.

python -m bench.schedule_peak_bounds < ways-256.jsonl
"""

import json
import sys
from itertools import product

from bench.schedule_compact import pool_stats
from bench.schedule_compact import report as compact


MIB = 1 << 20


def interval(printed):
    """Integer byte endpoints for a nonnegative MiB reading rounded to even."""
    if not float(printed).is_integer() or printed < 0:
        raise ValueError("expected peaks rounded to whole MiB")
    value = int(printed)
    width = MIB // 2 - value % 2
    return max(0, value * MIB - width), value * MIB + width


def feasible(row, extra):
    """Enumerate possible memberships for all common reference values."""
    if extra not in (0, 2, "one_percent"):
        raise ValueError("unsupported allowance")
    plans = row["ways"]
    spans = [interval(p["peak_mib"]) for p in plans]
    lo, hi = map(
        max, zip(interval(row["hand_peak_mib"]), spans[row["rules"]], strict=True)
    )

    def cap(x):
        return x * 101 // 100 if extra == "one_percent" else x + extra * MIB

    # A way first becomes possible at its lower byte limit, and becomes
    # compulsory at its upper one. Visit only the breakpoints of these sets.
    points = {lo}
    for span in spans:
        for edge in span:
            start = (
                (100 * edge + 100) // 101
                if extra == "one_percent"
                else edge - extra * MIB
            )
            if lo < start <= hi:
                points.add(start)
    seen = set()
    for ref in sorted(points):
        limit = cap(ref)
        fixed = {i for i, (_, high) in enumerate(spans) if high <= limit}
        fixed.add(row["rules"])
        optional = [
            i for i, (low, _) in enumerate(spans) if i not in fixed and low <= limit
        ]
        for flags in product((False, True), repeat=len(optional)):
            indices = frozenset(
                fixed.union(i for i, keep in zip(optional, flags, strict=True) if keep)
            )
            if indices not in seen:
                seen.add(indices)
                yield [plans[i] for i in sorted(indices)]


def audit(row, extra):
    rules = row["ways"][row["rules"]]
    scenarios = [
        pool_stats(pool, rules, row["hand_ms"]) for pool in feasible(row, extra)
    ]
    best = [p["best_ms"] for p in scenarios]
    if row["left_out_over_3x"] and max(best) > 3 * row["ways"][row["best"]]["ms"]:
        raise ValueError("censoring can affect the feasible winner")
    result = dict(
        case=[row["case"], row["way"]],
        scenarios=len(scenarios),
        best_ms=[min(best), max(best)],
    )
    for field in ("rules_loss", "vs_hand", "shared_loss", "ranked", "reserve"):
        losses = [p[field] for p in scenarios]
        result[field] = [min(losses), max(losses)]
    return result


def summarize(cases):
    result = dict(
        rows=len(cases),
        ambiguous=sum(c["scenarios"] > 1 for c in cases),
        changed_best=sum(c["best_ms"][0] != c["best_ms"][1] for c in cases),
    )
    for field in ("rules_loss", "vs_hand", "shared_loss", "ranked", "reserve"):
        result[field] = [
            sum(c[field][i] <= 0.05 + 1e-14 for c in cases) for i in (1, 0)
        ]
    return result


def report(header, rows):
    rows = list(rows)
    checked = compact(header, rows)
    output = {}
    for label, extra in (
        ("strict", 0),
        ("one_percent", "one_percent"),
        ("plus_two", 2),
    ):
        all_rows = [audit(r, extra) for r in rows]
        valid = [
            x
            for x, c in zip(all_rows, checked["cases"], strict=True)
            if not c["unknown_peaks"]
        ]
        complete = [
            x
            for x, c in zip(all_rows, checked["cases"], strict=True)
            if not c["unknown_peaks"] and not c["omitted"]
        ]
        output[label] = dict(
            positive=summarize(valid),
            complete=summarize(complete),
            assuming_rounded_zeros=summarize(all_rows),
            cases=all_rows,
        )
    return output


if __name__ == "__main__":
    data = map(json.loads, sys.stdin)
    print(json.dumps(report(next(data), data), indent=2, allow_nan=False))
