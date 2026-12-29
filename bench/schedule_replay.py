"""Replay archived fit timings on a common set of complete draws.

python -m bench.schedule_replay --device A40 --commit e304bf58 plain callbacks

The first named variant is mandatory. Compare the best recorded times within
each portfolio, assuming perfect per-draw selection. This is in-sample, with
equal weight per matched draw and no correction for missing draws, timing noise
or unrecorded differences (e.g. toolchain). It does not measure new kernels,
selection overhead, memory feasibility, package size or transfer performance.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict

from bench.schedule_portfolio import select


def replay(rows, *, commit, device, variants):
    """Keep distinct settings separate, even when a draw ID is reused."""
    duplicate = len(set(variants)) != len(variants)
    if not commit or not device or len(variants) < 2 or duplicate:
        raise ValueError("specify commit, device and at least two distinct variants")
    outputs = {"variant", "ms", "first_ms", "peak_MiB", "calls", "took", "ran"}
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("split") != "fit":
            continue
        if row.get("commit") != commit or row.get("device") != device:
            continue
        if row.get("variant") not in variants:
            continue
        draw = row.get("draw")
        numeric = type(draw) in (int, float) and math.isfinite(draw)
        if not numeric and not (isinstance(draw, str) and draw.strip()):
            raise ValueError("invalid draw identifier")
        if any(not row.get(k) for k in ("case", "shape", "coils")):
            raise ValueError("missing workload identity")
        ms = row.get("ms")
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
            raise ValueError("invalid fit timing")
        identity = {k: v for k, v in row.items() if k not in outputs}
        key = json.dumps(identity, sort_keys=True, allow_nan=False)
        groups[key][row["variant"]].append(ms)
    costs = {
        key: {name: statistics.median(times[name]) for name in variants}
        for key, times in groups.items()
        if len(times) == len(variants)
    }
    if not costs:
        raise ValueError("no complete matched fit profiles")
    curve = []
    for cap in range(1, len(variants) + 1):
        result = select(costs, fallback=variants[0], max_variants=cap, exhaustive=True)
        curve.append(
            {
                "limit": cap,
                "portfolio": result["portfolio"],
                "mean_loss": result["mean_loss"],
                "worst_loss": result["worst_loss"],
            }
        )
    return {
        "commit": commit,
        "device": device,
        "split": "fit",
        "variants": variants,
        "matched": len(costs),
        "incomplete": len(groups) - len(costs),
        "curve": curve,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default="bench/timings.jsonl")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("variants", nargs="+")
    args = parser.parse_args()
    with open(args.path, encoding="utf-8") as source:
        report = replay(
            (json.loads(line) for line in source if line.strip()),
            commit=args.commit,
            device=args.device,
            variants=args.variants,
        )
    print(json.dumps(report, allow_nan=False))
