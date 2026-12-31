"""When should a trial measure the separate kernels' scratch on a card?

Replay one pinned development export. Only scores and declared work may
trigger a probe. The measured spare from #554 is a retrospective proxy
for the resulting workspace limit, not a reading of release_scratch.
"""

import gzip
import json
import math
import sys

from bench.schedule_a40_rounds import archive
from bench.schedule_headroom import screen


def triggers(candidates, limit):
    pool = [c for c in candidates if c["state"] == "eligible"]
    if not pool or any(
        c.get("predicted_s") is None
        or not math.isfinite(c["predicted_s"])
        or c["predicted_s"] < 0
        for c in pool
    ):
        raise ValueError("need finite scores")
    ranked = sorted(pool, key=lambda c: c["predicted_s"])
    if not any(c["work_bytes"] <= limit for c in ranked):
        raise ValueError("no baseline")
    # Keep the first occurrence of each pass sequence, regardless of width.
    plans = {}
    for c in ranked:
        plans.setdefault(c["name"].rsplit(" / ", 1)[0], c)

    def outside(c):
        return c["work_bytes"] > limit

    distinct = list(plans.values())
    return dict(
        first=outside(ranked[0]),
        top3=any(map(outside, ranked[:3])),
        plans2=any(map(outside, distinct[:2])),
        plans3=any(map(outside, distinct[:3])),
        any=any(map(outside, ranked)),
    )


def replay(row, cap):
    audit = screen(row, cap)
    before = audit["screens"]["card"]
    spare = audit["screens"]["measured"]
    flags = triggers(row["candidates"], before["limit"])
    outcomes = {}
    for name, probe in flags.items():
        limit = max(before["limit"], spare["limit"]) if probe else before["limit"]
        outcomes[name] = dict(
            probe=probe,
            miss=limit < audit["near"],
            over=audit["unsafe"] is not None and limit >= audit["unsafe"],
        )
    return dict(
        name=row["name"], way=row["case"]["way"], before=before, outcomes=outcomes
    )


def run(data):
    checked = archive(data)
    rows = []
    for row, case in zip(
        map(json.loads, data.splitlines()), checked["cases"], strict=True
    ):
        if row["case"] != case["case"]:
            raise ValueError("case order changed")
        if "problems" not in case and not case["uncertain"]:
            rows.append(replay(row, case["reference_cap"]["cap_bytes"]))
    counts = {
        k: {
            field: sum(r["outcomes"][k][field] for r in rows)
            for field in ("probe", "miss", "over")
        }
        for k in rows[0]["outcomes"]
    }
    return dict(export=checked["export"], valid=len(rows), counts=counts, rows=rows)


if __name__ == "__main__":
    with gzip.open(sys.stdin.buffer) as f:
        print(json.dumps(run(f.read()), indent=2))
