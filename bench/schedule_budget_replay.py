"""Replay named development plans with and without a measured reference cap.

python -m bench.schedule_budget_replay manifest.json < development.jsonl
The cap uses observed peaks and is an offline diagnostic only. A missing
or zero peak invalidates that comparison. It cannot certify feasibility.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

from bench.schedule_prediction import report as validate
from bench.schedule_search import native_candidates


def compare(row, candidates):
    """Match the first scored and top-three conventions of #440."""
    times = row["evaluation_ms"]
    names = [c["name"] for c in candidates]
    scored = [c["name"] for c in candidates if c.get("predicted_s") is not None]
    result = dict(count=len(names), scored=len(scored))
    if not names:
        return result
    ms = {n: median(times[n]) for n in names}
    best = min(ms, key=ms.get)
    result.update(best=best, best_ms=ms[best])
    selected = row["selected"]
    if selected in ms:
        result["default_loss"] = ms[selected] / ms[best] - 1
    if scored:
        top = scored[:3]
        result.update(
            predicted=scored[0],
            predicted_loss=ms[scored[0]] / ms[best] - 1,
            top=top,
            pruning_loss=min(ms[n] for n in top) / ms[best] - 1,
        )
        if len(times[best]) >= 5:
            winner = min(top, key=lambda n: median(times[n][:3]))
            later = {n: median(times[n][3:]) for n in names}
            result.update(
                trial=winner,
                trial_loss=later[winner] / min(later.values()) - 1,
                selection_loss=later[winner] / min(later[n] for n in top) - 1,
            )
    return result


def audit(row):
    candidates = native_candidates(
        row["candidates"], score=lambda c: c.get("predicted_s")
    )
    full = compare(row, candidates)
    result = dict(case=row["case"], unrestricted=full)
    ref = row.get("reference", {})
    cap = ref.get("peak_bytes")
    if ref.get("peak_measured") is not True or not cap or not ref.get("peak_scope"):
        return dict(result, reason="unmeasured reference peak or scope")
    result["cap_bytes"] = cap
    unknown = [c["name"] for c in candidates if not c.get("peak_bytes")]
    if unknown:
        return dict(result, reason="unknown plan peak", unknown=unknown)
    selected = next(c for c in candidates if c["name"] == row["selected"])
    if ref.get("picked_peak_bytes") not in (None, selected["peak_bytes"]):
        raise ValueError("inconsistent selected peak")
    # Use full-run medians only for the memory frontier, never for trial selection.
    result["near_best_peak_bytes"] = min(
        c["peak_bytes"]
        for c in candidates
        if median(row["evaluation_ms"][c["name"]]) <= full["best_ms"] * 1.05
    )
    feasible = [c for c in candidates if c["peak_bytes"] <= cap]
    limited = compare(row, feasible)
    result["limited"] = limited
    if not feasible:
        return dict(result, reason="no measured plan fits")
    limited["cost_of_cap"] = limited["best_ms"] / full["best_ms"] - 1
    if ref.get("paired") is True and ref.get("ms"):
        limited["best_vs_hand"] = limited["best_ms"] / median(ref["ms"]) - 1
    return result


def summary(cases, field):
    pools = [case[field] for case in cases if case.get(field, {}).get("count")]
    result = dict(
        pools=len(pools),
        plans=sum(p["count"] for p in pools),
        fully_scored=sum(p["count"] == p["scored"] for p in pools),
    )
    for method in ("default", "predicted", "pruning", "trial", "selection"):
        losses = [p[method + "_loss"] for p in pools if method + "_loss" in p]
        result[method] = dict(
            evaluated=len(losses),
            within_5pct=sum(v <= 0.05 + 1e-14 for v in losses),
            worst_observed=max(losses, default=None),
        )
    return result


def report(manifest, rows):
    rows = list(rows)
    checked = validate(manifest, rows, diagnostic=True)
    cases = [
        item if "problems" in item else audit(row)
        for row, item in zip(rows, checked["cases"][: len(rows)], strict=True)
    ]
    cases.extend(checked["cases"][len(rows) :])
    measured = [c for c in cases if "near_best_peak_bytes" in c]
    return dict(
        expected=checked["expected"],
        measured=len(measured),
        near_best_fits=sum(
            c["near_best_peak_bytes"] <= c["cap_bytes"] for c in measured
        ),
        no_fit=sum(not c["limited"]["count"] for c in measured),
        unrestricted=summary(cases, "unrestricted"),
        limited=summary(cases, "limited"),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    suite = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(
        json.dumps(report(suite, map(json.loads, sys.stdin)), indent=2, allow_nan=False)
    )
