"""Paired CPU replay with and without a necessary image-admission check."""

import json
from statistics import median

import torch

from bench.cg_map_choice import study


def compare(seed, rate, shift):
    runs = {True: [], False: []}
    for turn in range(3):
        first = bool((seed + turn) % 2)
        for enabled in (first, not first):
            runs[enabled].append(list(study(seed, rate, shift, prune=enabled)))
    for i, base in enumerate(runs[False][0]):
        row = runs[True][0][i]
        trace = row["history"]
        for records in runs.values():
            if any(
                r[i]["selected"] != base["selected"]
                or r[i].get("image_error") != base.get("image_error")
                for r in records
            ):
                raise AssertionError("selection or image error changed")
        for a, b in zip(base["history"], trace, strict=True):
            if a["storage"] != b["storage"]:
                raise AssertionError("order changed")
            if b["reason"] == "estimate floor" and a["reason"] == "accepted":
                raise AssertionError("excluded admissible result")
        yield dict(
            **row,
            baseline_products=base["products"],
            baseline_ms=median(r[i]["total_ms"] for r in runs[False]),
            pruned_ms=median(r[i]["total_ms"] for r in runs[True]),
            extra_adjoints=sum(t.get("extra_adjoints", 0) for t in trace),
            skipped=sum(t["reason"] == "estimate floor" for t in trace),
        )


def main():
    torch.set_num_threads(1)
    list(study(254, 0.5, 0.1, prune=True))
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in compare(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
