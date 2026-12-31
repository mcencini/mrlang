"""Audit unforced CPU controls and replay changes in the worker count.

python -m bench.schedule_way_controls
"""

import json
import math
from statistics import median

from bench.schedule_regret import _median
from bench.schedule_score import DATA
from bench.schedule_way_score import prepare


def summarize(gaps):
    return dict(
        count=len(gaps),
        within_5pct=sum(g <= 0.05 + 1e-14 for g in gaps),
        p95=sorted(gaps)[math.ceil(0.95 * len(gaps)) - 1],
        worst=max(gaps),
    )


def controls(data):
    gaps = []
    mismatch = []
    for seed, product in data.items():
        row = product.row
        auto = row["automatic"]
        first = row["candidates"][0]
        if first["name"] != row["selected"] or not 0 <= auto["image_error"] < 2e-5:
            raise ValueError("invalid automatic comparison")
        samples = row["evaluation_ms"]
        if any(len(v) != len(auto["ms"]) for v in samples.values()):
            raise ValueError("incomplete automatic control")
        if any(
            first[k] != auto[k]
            for k in ("launches", "work_bytes", "parts", "passes", "moved_bytes")
        ):
            mismatch.append(seed)
        gaps.append(_median(auto["ms"]) / min(map(median, samples.values())) - 1)
    return dict(summarize(gaps), metadata_mismatch=mismatch)


def transfer(source, target):
    """Choose on one worker count, evaluate on fresh samples at the other."""
    if source.keys() != target.keys():
        raise ValueError("unmatched seeds")
    gaps = []
    for seed, product in source.items():
        case = product.row["case"]
        other = target[seed].row
        keys = set(case) | set(other["case"])
        if any(
            case.get(k) != other["case"].get(k)
            for k in keys - {"threads", "order_seed"}
        ):
            raise ValueError("changed product or build")
        times = product.row["evaluation_ms"]
        pick = min(times, key=lambda name: median(times[name]))
        fresh = other["evaluation_ms"]
        if pick in fresh:
            gaps.append(median(fresh[pick]) / min(map(median, fresh.values())) - 1)
    return dict(summarize(gaps) if gaps else {}, unavailable=len(source) - len(gaps))


def read(label, run):
    with (DATA / f"cpu-{label}-{run}.jsonl").open(encoding="utf-8") as file:
        return prepare(map(json.loads, file))


if __name__ == "__main__":
    for run in (1, 2):
        one, four = read("named", run), read("four", run)
        print(
            json.dumps(
                dict(
                    run=run,
                    one=controls(one),
                    four=controls(four),
                    one_to_four=transfer(one, four),
                    four_to_one=transfer(four, one),
                ),
                indent=2,
            )
        )
