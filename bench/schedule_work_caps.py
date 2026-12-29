"""Test workspace screens against measured peaks in the pinned A40 exports.

python -m bench.schedule_work_caps < schedules-192.jsonl.gz
"""

import gzip
import json
import sys

from bench.schedule_a40_rounds import archive


def screen(row, cap):
    """Diagnose false admissions without assuming a parts estimate or free RAM."""
    pool = [c for c in row["candidates"] if c["state"] == "eligible"]
    rules = next(c for c in pool if c["name"] == row["selected"])
    work = rules["work_bytes"]
    if any(c["work_bytes"] < 0 or c["peak_bytes"] < c["work_bytes"] for c in pool):
        raise ValueError("invalid workspace or peak")
    wrong = [c for c in pool if c["peak_bytes"] > cap]
    most = work + max(32 << 20, work // 100)
    return dict(
        cap_bytes=cap,
        rules_work=work,
        rules_peak=rules["peak_bytes"],
        strict_work=[c["name"] for c in wrong if c["work_bytes"] <= work],
        padded_work=[c["name"] for c in wrong if c["work_bytes"] <= most],
        same_work=[
            dict(name=c["name"], peak=c["peak_bytes"])
            for c in wrong
            if c["work_bytes"] == work
        ],
    )


def audit(data):
    checked = archive(data)
    valid = []
    skipped = []
    for row, case in zip(
        map(json.loads, data.splitlines()), checked["cases"], strict=True
    ):
        if row["case"] != case["case"]:
            raise ValueError("case order changed")
        if "problems" in case or case["uncertain"]:
            skipped.append(case["case"])
            continue
        valid.append(
            dict(
                case=row["case"],
                name=row["name"],
                rules=row["selected"],
                **{
                    k: screen(row, case[k]["cap_bytes"])
                    for k in ("reference_cap", "one_percent")
                },
            )
        )
    counts = {
        k: {
            field: sum(bool(r[k][field]) for r in valid)
            for field in ("strict_work", "padded_work", "same_work")
        }
        for k in ("reference_cap", "one_percent")
    }
    return dict(export=checked["export"], counts=counts, cases=valid, skipped=skipped)


if __name__ == "__main__":
    with gzip.open(sys.stdin.buffer) as source:
        print(json.dumps(audit(source.read()), indent=2))
