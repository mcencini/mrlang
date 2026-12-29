"""Sensitivity of the #440 development export to whole-MiB rounding.

python -m bench.schedule_peak_bounds < ways-256.jsonl
"""

import json
import sys
from itertools import product

from bench.schedule_compact import pool_stats
from bench.schedule_compact import report as compact


def feasible(row, extra):
    """Enumerate possible memberships, assuming nearest MiB with ties to even."""
    if extra not in (0, 2):
        raise ValueError("use the strict cap or the archived two MiB allowance")
    plans = row["ways"]
    cap = max(row["hand_peak_mib"], plans[row["rules"]]["peak_mib"]) + extra
    if not all(
        float(p).is_integer()
        for p in [row["hand_peak_mib"], *(p["peak_mib"] for p in plans)]
    ):
        raise ValueError("expected peaks rounded to whole MiB")
    fixed, boundary = [], []
    for i, p in enumerate(plans):
        if i == row["rules"] or p["peak_mib"] < cap:
            fixed.append(p)
        elif p["peak_mib"] == cap:
            boundary.append(p)
    for flags in product((False, True), repeat=len(boundary)):
        yield fixed + [p for p, keep in zip(boundary, flags, strict=True) if keep]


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
    for label, extra in (("strict", 0), ("plus_two", 2)):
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
