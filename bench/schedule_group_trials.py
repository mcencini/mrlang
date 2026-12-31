"""Replay equal three-name shortlists on checked development decisions.

python -m bench.schedule_group_trials manifest.json < development.jsonl
The primary comparison uses the #412 reference cap. For processor records
without measured peaks use --unrestricted or --rules-work.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from bench.schedule_budget_replay import report as budget_report
from bench.schedule_diverse_trials import diverse
from bench.schedule_prediction import losses, summarize
from bench.schedule_search import native_candidates
from bench.schedule_way_score import shortlist


def portfolios(default, order):
    """Keep the rules in every list. Protect one ranked challenger in spill."""
    ranked = shortlist(default, order)
    keep = ranked[:2]
    kinds = {n.rsplit(" / ", 1)[-1].split()[0] for n in keep}
    # Vary execution family before varying just its width or grouping.
    spare = next(
        (n for n in order if n.rsplit(" / ", 1)[-1].split()[0] not in kinds), None
    )
    forms = {n.partition(" / ")[0] for n in keep}
    alternate = next((n for n in order if n.partition(" / ")[0] not in forms), None)
    # Protect the first two slots. Only diversify if all three are the
    # same pass sequence, regardless of traversal width or grouping.
    reserve = ranked.copy()
    if len(ranked) == 3 and len({n.rsplit(" / ", 1)[0] for n in ranked}) == 1:
        plan = default.rsplit(" / ", 1)[0]
        reserve[2] = next(
            (n for n in order if n.rsplit(" / ", 1)[0] != plan), ranked[2]
        )
    return dict(
        ranked=ranked,
        reserve=reserve,
        form=keep + [alternate] if alternate is not None else ranked,
        sequence=diverse(default, order, "sequence"),
        traversal=diverse(default, order, "traversal"),
        spill=keep + [spare] if spare is not None else ranked,
    )


def replay(row, cap, field, resource="peak_bytes"):
    items = native_candidates(row["candidates"], score=lambda c: c.get(field))
    if cap is not None:
        if any(c.get(resource) is None for c in items):
            return "missing resource measurement"
        items = [c for c in items if c[resource] <= cap]
    if any(c.get(field) is None for c in items):
        return "missing rank input"
    order = [c["name"] for c in items]
    samples = {n: row["evaluation_ms"][n] for n in order}
    if min(map(len, samples.values())) < 5:
        return "too few rounds"
    choices = {}
    for method, keep in portfolios(row["selected"], order).items():
        result = losses(
            dict(row, evaluation_ms=samples),
            dict(predicted=order[0], shortlist=keep),
            split=True,
        )
        result["shortlist"] = keep
        result["spent_ms"] = sum(sum(samples[k][:3]) for k in keep)
        choices[method] = result
    return choices


def report(
    manifest, rows, *, unrestricted=False, rules_work=False, field="predicted_s"
):
    if unrestricted and rules_work:
        raise ValueError("choose a single budget")
    if field not in ("predicted_s", "moved_bytes"):
        raise ValueError("use a static ranking field")
    rows = list(rows)
    checked = budget_report(manifest, rows)
    refused = Counter()
    included = []
    for i, case in enumerate(checked["cases"]):
        if "problems" in case:
            refused[", ".join(case["problems"])] += 1
            continue
        if rules_work:
            row = rows[i]
            resource = "work_bytes"
            cap = next(
                c.get(resource)
                for c in row["candidates"]
                if c["state"] == "eligible" and c["name"] == row["selected"]
            )
            if cap is None:
                refused["missing rules workspace"] += 1
                continue
        elif not unrestricted and "reference_cap" not in case:
            refused[case["reason"]] += 1
            continue
        else:
            resource = "peak_bytes"
            cap = None if unrestricted else case["reference_cap"]["cap_bytes"]
        result = replay(rows[i], cap, field, resource)
        if isinstance(result, str):
            refused[result] += 1
        else:
            included.append(dict(case=case["case"], cap_bytes=cap, choices=result))
    methods = {}
    if included:
        for method in included[0]["choices"]:
            values = [c["choices"][method] for c in included]
            stats = summarize([dict(split=v) for v in values], split=True)
            stats["changed"] = sum(
                set(c["choices"]["ranked"]["shortlist"]) != set(v["shortlist"])
                for c, v in zip(included, values, strict=True)
            )
            stats["median_spent_ms"] = median(v["spent_ms"] for v in values)
            methods[method] = stats
    return dict(
        expected=checked["expected"],
        included=len(included),
        excluded=refused,
        field=field,
        unrestricted=unrestricted,
        rules_work=rules_work,
        methods=methods,
        cases=included,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--unrestricted", action="store_true")
    group.add_argument("--rules-work", action="store_true")
    parser.add_argument("--traffic", action="store_true")
    args = parser.parse_args()
    output = report(
        json.loads(args.manifest.read_text()),
        map(json.loads, sys.stdin),
        unrestricted=args.unrestricted,
        rules_work=args.rules_work,
        field="moved_bytes" if args.traffic else "predicted_s",
    )
    print(json.dumps(output, indent=2, allow_nan=False))
