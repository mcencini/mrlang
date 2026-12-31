"""Reorder CPU SENSE map trials at fixed image and storage budgets."""

import json
import math
from statistics import median

import torch

from bench.cg_map_choice import study


def predict(coils, shift, tolerance):
    """For unit-normalized maps and an exact solve, estimate FP16 eligibility."""
    delta = 2**-11 + math.sqrt(2 * coils) * 2**-25
    q = 1 + delta
    ratio = delta * (q + math.hypot(q, math.sqrt(shift))) / (2 * shift)
    return "fp16" if ratio <= tolerance / (1 + tolerance) else "byte16x16"


def compare(seed, rate, shift, *, repeats=3):
    plans = {
        "smallest": None,
        "block": "byte16x16",
        "estimate": predict(4, shift, 0.01),
    }
    runs = {name: [] for name in plans}
    names = list(plans)
    for turn in range(repeats):
        start = (seed + turn) % len(plans)
        for name in names[start:] + names[:start]:
            (row,) = study(
                seed,
                rate,
                shift,
                prune=True,
                reuse=True,
                extra=("int16", "byte16x16"),
                budgets=[(4516, 0.01)],
                preferred=plans[name],
            )
            runs[name].append(row)
    for name, rows in runs.items():
        first = rows[0]
        if any(
            row.get(k) != first.get(k)
            for row in rows
            for k in ("selected", "image_error", "products")
        ):
            raise AssertionError("inconsistent decision")
        times = [r["total_ms"] for r in rows]
        yield dict(**first, policy=name, times=times, median_ms=median(times))


def main():
    torch.set_num_threads(1)
    list(compare(254, 0.5, 0.1, repeats=1))
    list(compare(254, 0.5, 0.001, repeats=1))
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in compare(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
