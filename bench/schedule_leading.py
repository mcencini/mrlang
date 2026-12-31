"""Replay the #457 leading filter on each pinned #456 development export.

python -m bench.schedule_leading < schedules-192.jsonl.gz
The two retrospective measured caps and fixed timing rounds are diagnostics.
"""

import gzip
import json
import sys
from collections import Counter
from statistics import median

from bench.schedule_a40_rounds import archive, unpack
from bench.schedule_group_trials import portfolios
from bench.schedule_search import native_candidates


def feasible_costs(row, cap):
    eligible = native_candidates(row["candidates"])
    costs = {
        c["name"]: c.get("predicted_s") for c in eligible if c["peak_bytes"] <= cap
    }
    default = row["selected"]
    if not costs or default != next(iter(costs)) or None in costs.values():
        raise ValueError("need a first feasible rules choice and complete predictions")
    return costs


def pools(row, cap):
    costs = feasible_costs(row, cap)
    default = row["selected"]
    order = sorted(costs, key=costs.get)
    # #457 _choices.leading uses a union, hence up to four names.
    lead = {default, *order[:3]}
    spill = set(portfolios(default, order)["spill"])
    for name in order:
        if len(spill) == len(lead):
            break
        spill.add(name)
    return list(costs), {
        k: [n for n in costs if n in keep]
        for k, keep in (("leading", lead), ("spill", spill))
    }


def replay(row, cap):
    feasible, sets = pools(row, cap)
    return evaluate(feasible, sets, row["evaluation_ms"])


def evaluate(feasible, sets, samples):
    """Score native-order shortlists on the same disjoint timing rounds."""
    later = {n: median(samples[n][3:]) for n in feasible}
    best = min(later.values())
    result = {}
    for method, keep in sets.items():
        retained = min(later[n] for n in keep)
        stats = dict(
            names=keep,
            oracle_loss=retained / best - 1,
            spent_ms=sum(sum(samples[n][:3]) for n in keep),
        )
        for rule, stat in (("minimum", min), ("median", median)):
            selected = min(keep, key=lambda n: stat(samples[n][:3]))
            stats[rule] = dict(
                name=selected,
                loss=later[selected] / best - 1,
                selection_loss=later[selected] / retained - 1,
            )
        result[method] = stats
    return dict(
        count=len(feasible), best=[k for k, t in later.items() if t == best], **result
    )


def summarize(rows):
    def metrics(values):
        return dict(within=sum(v <= 0.05 + 1e-14 for v in values), worst=max(values))

    result = dict(
        rows=len(rows),
        feasible=sum(r["count"] for r in rows),
        widths=Counter(len(r["leading"]["names"]) for r in rows),
        different_lists=sum(r["leading"]["names"] != r["spill"]["names"] for r in rows),
    )
    for method in ("leading", "spill"):
        values = [r[method] for r in rows]
        result[method] = dict(
            oracle=metrics([v["oracle_loss"] for v in values]),
            changed=sum(v["minimum"]["name"] != v["median"]["name"] for v in values),
            median_spent_ms=median(v["spent_ms"] for v in values),
        )
        for rule in ("minimum", "median"):
            result[method][rule] = dict(
                total=metrics([v[rule]["loss"] for v in values]),
                selection=metrics([v[rule]["selection_loss"] for v in values]),
            )
    return result


def study(data):
    checked = archive(data)
    rows = [unpack(json.loads(line))[0] for line in data.splitlines()]
    result = dict(export=checked["export"], inventory=len(rows))
    for key in ("reference_cap", "one_percent"):
        cases = []
        for row, case in zip(rows, checked["cases"], strict=True):
            if "problems" in case:
                continue
            cap = case[key]["cap_bytes"]
            cases.append(
                dict(
                    case=row["case"],
                    uncertain=case["uncertain"],
                    cap_bytes=cap,
                    **replay(row, cap),
                )
            )
        result[key] = dict(
            all_rows=summarize(cases),
            excluding_uncertain=summarize([r for r in cases if not r["uncertain"]]),
            cases=cases,
        )
    return result


if __name__ == "__main__":
    with gzip.open(sys.stdin.buffer) as source:
        print(json.dumps(study(source.read()), indent=2, allow_nan=False))
