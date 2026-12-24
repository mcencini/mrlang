"""Fit the cost model of src/mrlang/_choices.py to the timings on record, and
check it on those that were set aside.

    PYTHONPATH=src python tools/fit_cost.py [--rows] [--held]

``bench/timings.jsonl`` holds one timing a line (``src/tests/bench_choices.py``
writes them).  Lines marked ``held`` are not fitted, and only looked at when asked for:
a formula improved after seeing them needs new ones.  Printed are the numbers
for ``_choices.REACHED`` (what passes of real operators reach of a machine's
raw speeds), how far the predictions are off, and what matters: how often the
way that is predicted fastest is the fastest, and what the others cost in
time and memory.  Needs scipy.

Positive coefficients for counted features, fitted to relative times, as in
Halide's src/autoschedulers/adams2019 (cost_model_generator.cpp, `loss`).
"""

import argparse
import math
import statistics

import cost_cases
import numpy as np
from mrlang import _choices, _counts
from scipy.optimize import least_squares

NAMES = ("memory", "cache", "library", "apart", "lines", "launch", "products")


def passes(r: dict) -> tuple[list, int]:
    """The passes of a record's way of running, and how often they run."""
    r, times = dict(r), 1
    if r["variant"] == "plain-each":
        times, r["frames"] = r["frames"], 1
    times *= 2 ** r.get("splits", 0)
    if len(r["shape"]) == 3 and kind(r) == "cuda":
        times, r["coils"] = times * r["coils"], 1  # a coil at a time
    op = cost_cases.made(r)
    count = _counts.lines if r["variant"].startswith("lines") else _counts.plain
    return count(op), times


def kind(r: dict) -> str:
    return "cpu" if "cores" in r else "cuda"


def group(r: dict) -> tuple:
    if "draw" in r:
        return r["device"], r["draw"]
    keys = ("device", "case", "shape", "coils", "rank", "frames")
    return tuple(str(r.get(k)) for k in keys)


def fitted(rows: list, raw) -> dict:
    counted = [passes(r) for r in rows]
    took = np.array([r["ms"] * 1e-3 for r in rows])

    def off(p):
        m = scaled(raw, dict(zip(NAMES, np.exp(p), strict=True)))
        told = np.array([_choices.seconds(q, m) * k for q, k in counted])
        # A weak pull towards 1: a number no timing speaks about stays there.
        return np.concatenate([np.log(told / took), 0.1 * p])

    best = None
    for seed in range(6):
        start = np.random.default_rng(seed).normal(size=len(NAMES)) * 0.7
        got = least_squares(off, start, loss="soft_l1", f_scale=0.1)
        if best is None or got.cost < best.cost:
            best = got
    return dict(zip(NAMES, (float(v) for v in np.exp(best.x)), strict=True))


def scaled(raw, reached: dict):
    kept = _choices.REACHED["cpu"]
    _choices.REACHED["cpu"] = reached
    _choices._reached.cache_clear()
    try:
        return _choices._reached(raw, "cpu")
    finally:
        _choices.REACHED["cpu"] = kept
        _choices._reached.cache_clear()


def judged(rows: list, m, verbose: bool) -> None:
    ratios, groups = [], {}
    for r in rows:
        q, k = passes(r)
        told = 1e3 * k * _choices.seconds(q, m)
        ratios.append(told / r["ms"])
        groups.setdefault(group(r), []).append((r, told))
        if verbose:
            print(
                f"  {r['case']:16s}{str(r['shape']):16s}{r['coils']:3d} coils "
                f"{r['variant']:10s}{r.get('splits', 0)} {r['ms']:9.2f} ms, "
                f"told {told:9.2f}, {told / r['ms']:.2f}"
            )
    away = [abs(math.log(v)) for v in ratios]
    print(
        f"  {len(rows)} timings: off by {math.expm1(statistics.median(away)):.0%} "
        f"in the median, {math.expm1(sorted(away)[int(0.9 * len(away))]):.0%} for "
        "nine in ten"
    )
    right = close = tried = total = 0
    lost, more = [], []
    for found in groups.values():
        if len(found) < 2:
            continue
        total += 1
        least = min(r["ms"] for r, _ in found)
        fastest = next(r for r, _ in found if r["ms"] == least)
        taken, _ = min(found, key=lambda f: f[1])
        lost.append(taken["ms"] / least - 1)
        more.append(taken["peak_MiB"] - fastest["peak_MiB"])
        right += taken["ms"] <= 1.03 * least
        # What running the close ones once would settle.
        near = _choices.near({i: t * 1e-3 for i, (_, t) in enumerate(found)})
        close += min(found[i][0]["ms"] for i in near) <= 1.03 * least
        tried += len(near) > 1
    if total:
        print(
            f"  {total} choices: the fastest way (within 3 %) by formula {right}, "
            f"with a trial of the close ones ({tried} times) {close}"
        )
        print(
            f"  the formula loses {statistics.mean(lost):.1%} on average and "
            f"{max(lost):.0%} at worst, with {max(more)} MiB more at most"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", action="store_true")
    parser.add_argument(
        "--held",
        action="store_true",
        help="also judge the timings set aside: once, when nothing changes any more",
    )
    args = parser.parse_args()
    rows = [r for r in cost_cases.records() if "failed" not in r]
    # cuFFTDx has a transform rate of its own; not a choice of the formula.
    rows = [r for r in rows if r["variant"] != "lines-dx"]
    for device in sorted({r["device"] for r in rows}):
        raw = next((m for n, m in _choices.MACHINES.items() if device in n), None)
        if raw is None:
            print(f"{device}: raw speeds not on record")
            continue
        here = [r for r in rows if r["device"] == device]
        fit = [r for r in here if r.get("split") != "held"]
        held = [r for r in here if r.get("split") == "held"]
        reached = fitted(fit, raw)
        print(device, {n: float(f"{v:.3g}") for n, v in reached.items()})
        m = scaled(raw, reached)
        print(" fitted")
        judged(fit, m, args.rows)
        if held and args.held:
            print(" set aside")
            judged(held, m, args.rows)


if __name__ == "__main__":
    main()
