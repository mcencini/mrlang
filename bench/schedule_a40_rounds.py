"""Reproduce the three development exports from a7a5eec6, one at a time.

python -m bench.schedule_a40_rounds < schedules-192.jsonl.gz
"""

import gzip
import hashlib
import json
import sys

from bench.schedule_budget_replay import report
from bench.schedule_group_trials import replay
from bench.schedule_prediction import summarize

EXPORTS = {
    "9389fa3a489d05b0b06076c23349086890ea08d06b70a369627a0e6c2685ac58": "#448 192",
    "843d527df0031f8a9dc372e0b69810ffea010cf917c8cc1af6dff2736cb02731": "#440 256",
    "2b4af3548604538c88e38d3f8f77ad54a537b0dd527babecd0d0023df7767d7d": "#448 256 part",
}


def unpack(row):
    times = {}
    uncertain = []
    for c in row["candidates"]:
        if c["state"] != "eligible":
            if c.get("round_ms"):
                raise ValueError("timed refused name")
            continue
        if len(c["round_ms"]) != 9 or not 0 <= c["off"] < 2e-5:
            raise ValueError("missing rounds or image mismatch")
        times[c["name"]] = c["round_ms"]
        if c["peak_bytes"] < c["work_bytes"]:
            uncertain.append(c["name"])
    return dict(row, evaluation_ms=times), uncertain


def study(records):
    rows, flags = zip(*(unpack(r) for r in records), strict=True)
    # Retrospective inventory only. The pinned digest detects missing rows.
    cases = [r["case"] for r in rows]
    result = report(dict(cases=cases, handwritten=cases), rows)
    methods = {}
    for row, flag, case in zip(rows, flags, result["cases"], strict=True):
        case["uncertain"] = flag
        if "problems" in case:
            continue
        for key in ("reference_cap", "one_percent", "unrestricted"):
            pool = case[key]
            picks = replay(row, pool.get("cap_bytes"), "predicted_s")
            if isinstance(picks, str):
                raise ValueError(picks)
            pool["choices"] = picks
            for name, pick in picks.items():
                methods.setdefault(key, {}).setdefault(name, []).append(
                    dict(split=pick, uncertain=bool(flag))
                )
    result["portfolios"] = {
        key: {
            name: dict(
                all_rows=summarize(values, split=True),
                excluding_uncertain=summarize(
                    [v for v in values if not v["uncertain"]], split=True
                ),
            )
            for name, values in groups.items()
        }
        for key, groups in methods.items()
    }
    return result


def archive(data):
    digest = hashlib.sha256(data).hexdigest()
    if digest not in EXPORTS:
        raise ValueError("expected one complete a7a5eec6 development export")
    return dict(export=EXPORTS[digest], **study(map(json.loads, data.splitlines())))


if __name__ == "__main__":
    with gzip.open(sys.stdin.buffer) as source:
        print(json.dumps(archive(source.read()), allow_nan=False, indent=2))
