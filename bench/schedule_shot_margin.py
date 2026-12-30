"""Sensitivity of the #719 shot trial to forcing whole calls across placements."""

import hashlib
import json
import math
import subprocess
from collections import Counter

SOURCE = "823d8c6a1012cc7bd5a18d3e92b72104fd611c66"
FILES = {
    "5ba226b9": "289192e28821894708796467fafdfd000247c765d76ba580cdc4682e74bf74d8",
    "ccdce316": "b38d7e0f0f1a5327cdeac4822cd6b6e405c41e062489ebbb11facb3f28540a4e",
    "d5a3d192": "e856e3258966f9cde0237b8abbf5dba750088c51b63711f5856de2f31e56fcf0",
}


def margins(times):
    """Positive gaps favor kernels. Compare to every recorded alternative."""
    if any(
        len(v) != 10 or not all(0 < x < math.inf for x in v) for v in times.values()
    ):
        raise ValueError("expected ten complete positive measurements")
    kernels = times["kernels"]
    others = [v for n, v in times.items() if n != "kernels"]
    if not others:
        raise ValueError("no forced alternatives")
    nearest = [min(values) for values in zip(*others, strict=True)]
    paired = [x - y for x, y in zip(nearest, kernels, strict=True)]
    crossed = [x - y for x in nearest for y in kernels]
    # The least median of any five is rank three. The greatest is rank eight.
    lower = min(sorted(v)[2] for v in others) - sorted(kernels)[-3]
    return dict(
        paired_min=min(paired),
        paired_wins=sum(x > 0 for x in paired),
        crossed_min=min(crossed),
        crossed_wins=sum(x > 0 for x in crossed),
        five_min=lower,
    )


def summarize(row):
    trial = row["trial"]
    for field in ("call", "queued", "out_at"):
        if row[field].keys() != trial.keys():
            raise ValueError("different candidates")
    addresses = row["out_at"]["kernels"]
    if any(v != addresses for v in row["out_at"].values()):
        raise ValueError("different output probes across routes")
    ranges = {}
    for name, v in row["call"].items():
        by_address = [
            [x for x, a in zip(v, addresses, strict=True) if a == addr]
            for addr in set(addresses)
        ]
        ranges[name] = max(max(group) - min(group) for group in by_address)
    return dict(
        id=row["id"],
        selected=row["selected"],
        trial_gap=min(v for n, v in trial.items() if n != "kernels") - trial["kernels"],
        call=margins(row["call"]),
        queued=margins(row["queued"]),
        multiplicities=sorted(Counter(addresses).values()),
        within_probe=ranges,
    )


def main():
    for revision, digest in FILES.items():
        path = f"{SOURCE}:bench/schedule_data/shot-placements-{revision}.jsonl"
        data = subprocess.check_output(["git", "show", path])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("unexpected archive")
        counts = Counter()
        for line in data.splitlines():
            result = summarize(json.loads(line))
            counts[result["id"]] += 1
            print(
                json.dumps(
                    dict(revision=revision, start=counts[result["id"]], **result)
                )
            )


if __name__ == "__main__":
    main()
