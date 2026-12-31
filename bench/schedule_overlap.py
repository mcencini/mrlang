"""Replay #457 at 011a7911 and #456 spill on one pinned development export.

python -m bench.schedule_overlap --choices /tmp/choices-457.py < schedules-192.jsonl.gz
"""

import argparse
import ast
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from bench.schedule_a40_rounds import archive, unpack
from bench.schedule_group_trials import portfolios
from bench.schedule_leading import evaluate, feasible_costs

DIGEST = "ee50cbd65350830a9de9fffff749f76b237a5fb8cfc0ab44281fa3d81847bbe4"


def isolated(source):
    """Run only the pinned function, without module initialization or torch."""
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("expected _choices.py from 011a7911")
    (fn,) = (
        d
        for d in ast.parse(source).body
        if isinstance(d, ast.FunctionDef) and d.name == "leading"
    )
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "_choices.py", "exec"), scope)
    return scope["leading"]


def lists(costs, check=None):
    """Keep distinct rules, score winner and first other traversal."""
    if not costs:
        raise ValueError("need a feasible plan")
    rules = next(iter(costs))
    order = sorted(costs, key=costs.get)

    def manner(name):
        return name.rsplit(" / ", 1)[-1].split()[0]

    lead = {rules, order[0]}
    alternate = next((k for k in order if manner(k) != manner(order[0])), None)
    if alternate:
        lead.add(alternate)
    fill = lead.copy()
    for name in order:
        if len(fill) == 3:
            break
        fill.add(name)
    spill = portfolios(rules, order)["spill"]
    groups = {
        key: [k for k in costs if k in selected]
        for key, selected in (("leading", lead), ("fill", fill), ("spill", spill))
    }
    if check and groups["leading"] != check(costs):
        raise ValueError("replay disagrees with pinned function")
    if len(lead) == len(fill):
        reason = "full"
    elif alternate is None:
        reason = "one_traversal"
    elif rules == order[0]:
        reason = "rules_first"
    else:
        reason = "rules_alternate"
    return groups, reason


def replay(row, cap, check=None):
    predictions = feasible_costs(row, cap)
    names = list(predictions)
    groups, reason = lists(predictions, check)
    return dict(
        name=row["name"],
        way=row["case"]["way"],
        reason=reason,
        **evaluate(names, groups, row["evaluation_ms"]),
    )


def summarize(cases):
    result = dict(
        count=len(cases),
        reasons=Counter(r["reason"] for r in cases),
        different=sum(r["spill"]["names"] != r["fill"]["names"] for r in cases),
    )
    for method in ("leading", "fill", "spill"):
        values = [r[method] for r in cases]
        result[method] = dict(
            widths=Counter(len(v["names"]) for v in values),
            slots=sum(len(v["names"]) for v in values),
            spent_ms=sum(v["spent_ms"] for v in values),
            median_spent_ms=median(v["spent_ms"] for v in values),
            oracle=sum(v["oracle_loss"] <= 0.05 + 1e-14 for v in values),
            within=sum(v["minimum"]["loss"] <= 0.05 + 1e-14 for v in values),
            worst=max(v["minimum"]["loss"] for v in values),
        )
    return result


def study(data, check=None):
    report = archive(data)
    rows = [unpack(json.loads(line))[0] for line in data.splitlines()]
    result = dict(
        export=report["export"], inventory=len(rows), checked=check is not None
    )
    for key in ("reference_cap", "one_percent"):
        cases = [
            dict(
                ordinal=i,
                uncertain=bool(c["uncertain"]),
                **replay(r, c[key]["cap_bytes"], check),
            )
            for i, (r, c) in enumerate(zip(rows, report["cases"], strict=True))
            if "problems" not in c
        ]
        result[key] = dict(
            all_rows=summarize(cases),
            excluding_uncertain=summarize([r for r in cases if not r["uncertain"]]),
            cases=cases,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choices", type=Path)
    args = parser.parse_args()
    check = isolated(args.choices.read_bytes()) if args.choices else None
    with gzip.open(sys.stdin.buffer) as source:
        print(json.dumps(study(source.read(), check), indent=2, allow_nan=False))
