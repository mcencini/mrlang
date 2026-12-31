"""Offline screen tradeoffs in one pinned A40 development export."""

import gzip
import json
import sys
from statistics import median

from bench.schedule_a40_rounds import archive


def screen(row, cap):
    pool = [c for c in row["candidates"] if c["state"] == "eligible"]
    rules = next(c for c in pool if c["name"] == row["selected"])
    work = rules["work_bytes"]
    if rules["peak_bytes"] > cap or any(
        not 0 <= c["work_bytes"] <= c["peak_bytes"] for c in pool
    ):
        raise ValueError("invalid measured budget")
    feasible = [c for c in pool if c["peak_bytes"] <= cap]

    def time(c):
        return median(c["round_ms"])

    best = min(map(time, feasible))
    near = min(c["work_bytes"] for c in feasible if time(c) <= 1.05 * best)
    # First byte count that breaks the cap among recorded plans.
    unsafe = min((c["work_bytes"] for c in pool if c["peak_bytes"] > cap), default=None)

    def evaluate(limit):
        return dict(
            limit=limit, miss=limit < near, over=unsafe is not None and limit >= unsafe
        )

    limits = dict(
        strict=work,
        card=work + max(2 << 20, work // 100),
        old=work + max(32 << 20, work // 100),
        measured=work + cap - rules["peak_bytes"],
    )
    return dict(
        name=row["name"],
        way=row["case"]["way"],
        near=near,
        unsafe=unsafe,
        conflict=unsafe is not None and unsafe <= near,
        rules_conflict=unsafe is not None and unsafe <= max(work, near),
        screens={k: evaluate(v) for k, v in limits.items()},
    )


def audit(data):
    checked = archive(data)
    rows = []
    for row, case in zip(
        map(json.loads, data.splitlines()), checked["cases"], strict=True
    ):
        if row["case"] != case["case"]:
            raise ValueError("case order changed")
        if "problems" in case or case["uncertain"]:
            continue
        rows.append(screen(row, case["reference_cap"]["cap_bytes"]))
    counts = {
        name: {
            flag: sum(r["screens"][name][flag] for r in rows)
            for flag in ("miss", "over")
        }
        for name in rows[0]["screens"]
    }
    return dict(
        export=checked["export"],
        valid=len(rows),
        counts=counts,
        conflicts=sum(r["conflict"] for r in rows),
        rules_conflicts=sum(r["rules_conflict"] for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    with gzip.open(sys.stdin.buffer) as source:
        print(json.dumps(audit(source.read()), indent=2))
