"""Replay selective backfill on all three pinned #473 development exports."""

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

from bench.schedule_a40_rounds import EXPORTS, archive, unpack
from bench.schedule_leading import evaluate, feasible_costs
from bench.schedule_overlap import isolated, lists


def shortlists(costs, check=None):
    """Only backfill a two-name leading list, keeping prediction ties stable."""
    groups, _ = lists(costs, check)
    lead, fill = groups["leading"], groups["fill"]
    return dict(leading=lead, selective=fill if len(lead) == 2 else lead, fill=fill)


def partitions():
    """Each three trial rounds followed by their disjoint six scoring rounds."""
    for early in combinations(range(9), 3):
        yield early + tuple(i for i in range(9) if i not in early)


def score(cases, order):
    results = []
    for label, groups, times in cases:
        samples = {n: [t[i] for i in order] for n, t in times.items()}
        results.append((label, evaluate(samples, groups, samples)))
    outcome = dict(trial_rounds=[i + 1 for i in order[:3]])
    for method in ("leading", "selective", "fill"):
        choices = [result[method] for _, result in results]
        losses = [v["minimum"]["loss"] for v in choices]
        worst = max(range(len(losses)), key=losses.__getitem__)
        slots = sum(len(v["names"]) for v in choices)
        outcome[method] = dict(
            names=slots,
            samples=3 * slots,
            spent_ms=sum(v["spent_ms"] for v in choices),
            within=sum(loss <= 0.05 + 1e-14 for loss in losses),
            worst=losses[worst],
            worst_row=results[worst][0],
        )
    changes = []
    for label, result in results:
        a, b = result["selective"]["minimum"], result["fill"]["minimum"]
        if a["name"] != b["name"]:
            loss = (1 + a["loss"]) / (1 + b["loss"]) - 1
            changes.append(
                dict(row=label, selective=a["name"], fill=b["name"], loss=loss)
            )
    outcome["changed_from_fill"] = changes
    return outcome


def study(exports, check):
    rows = {"reference_cap": [], "one_percent": []}
    seen = set()
    for data in exports:
        report = archive(data)
        label = report["export"]
        if label in seen:
            raise ValueError("duplicate export")
        seen.add(label)
        pairs = zip(data.splitlines(), report["cases"], strict=True)
        for i, (line, case) in enumerate(pairs):
            if "problems" in case:
                continue
            row, _ = unpack(json.loads(line))
            for cap, cases in rows.items():
                costs = feasible_costs(row, case[cap]["cap_bytes"])
                times = {n: row["evaluation_ms"][n] for n in costs}
                cases.append((f"{label}:{i}", shortlists(costs, check), times))
    if seen != set(EXPORTS.values()):
        raise ValueError("expected all three pinned exports")
    return {
        cap: dict(rows=len(cases), splits=[score(cases, p) for p in partitions()])
        for cap, cases in rows.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("choices", type=Path)
    parser.add_argument("exports", type=Path, nargs=3)
    args = parser.parse_args()
    check = isolated(args.choices.read_bytes())
    data = (gzip.decompress(p.read_bytes()) for p in args.exports)
    print(json.dumps(study(data, check), allow_nan=False, indent=2))
