"""Check the launch score against explicit general-pass routes on the A40.

This comparison of absolute times cannot measure regret among unnamed plans.
Supply the two original groups files from 7f440321 as a directory.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench.schedule_groups import compare
from bench.schedule_score import DATA


def key(row):
    return (row["size"], row["case"], row["way"])


def match(row, counts):
    choices = [
        (form, p)
        for form, plans in row["forms"].items()
        for p in plans
        if p["chosen"]
        and all(
            p[k] == counts[k] for k in ("parts", "passes", "launches", "moved_bytes")
        )
    ]
    if len(choices) != 1:
        raise ValueError(f"ambiguous or missing plan for {key(row)}")
    form, plan = choices[0]
    cost = plan[{"planes": "planes_s", "launches": "predicted_s"}[counts["execution"]]]
    if cost is None or not math.isfinite(cost) or cost <= 0:
        raise ValueError("unscored execution")
    overhead = row["generated_s"]
    if not math.isfinite(overhead) or overhead < 0:
        raise ValueError("invalid application cost")
    return form, plan["name"], 1000 * (cost + overhead)


def audit(rows, manifest, groups):
    by_key = {}
    for row in rows:
        if key(row) in by_key:
            raise ValueError("repeated prediction")
        by_key[key(row)] = row
    timings = compare(groups)["tables"]
    if any(
        t["metadata"]["card"] != "A40"
        or t["metadata"]["coils"] != 8
        or t["metadata"]["libraries"] != "8a35ccca + #422 at cb0e8b53"
        for t in timings.values()
    ):
        raise ValueError("unexpected build or target")
    times = {
        (n, r["case"], r["way"]): r["passes_ms"]
        for n, t in timings.items()
        for r in t["rows"]
        if r["status"] != "missing"
    }
    results = []
    seen = set()
    for m in manifest:
        k = key(m)
        if k in seen or k not in by_key or k not in times:
            raise ValueError(f"missing or repeated case {k}")
        seen.add(k)
        form, name, predicted = match(by_key[k], m)
        measured = times[k]
        factor = max(predicted / measured, measured / predicted)
        results.append(
            dict(
                case=k,
                form=form,
                plan=name,
                predicted_ms=predicted,
                measured_ms=measured,
                factor=factor,
            )
        )
    results.sort(key=lambda r: r["factor"], reverse=True)
    factors = sorted(r["factor"] for r in results)
    return dict(
        count=len(results),
        unmatched=sorted(times.keys() - seen),
        median=median(factors),
        p80=factors[math.ceil(0.8 * len(factors)) - 1],
        worst=max(factors),
        cases=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    def read(path):
        return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))

    print(
        json.dumps(
            audit(
                read(DATA / "a40-predictions.jsonl"),
                read(DATA / "a40-plan-counts.jsonl"),
                [read(args.folder / f"groups-{n}.jsonl") for n in (192, 256)],
            ),
            indent=2,
        )
    )
