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
import functools
import json
import math
import statistics

import cost_cases
import numpy as np
from mrlang import _choices, _counts, _runtime, _schedules
from scipy.optimize import least_squares

NAMES = ("memory", "cache", "library", "apart", "lines", "launch", "products")
NAMES += ("fast", "crossing")
#: Ways of a normal operator off the grid (``bench_choices.py --schedules``).
SCHEDULES = ("sets", "grid", "pairs", "octet", "units")
#: The lengths paired_cuda.so has for the octet (MRLANG_OCTET_SIZES).
OCTET = (32, 64, 128, 192, 256, 384, 512)


def schedules(r: dict, m) -> list:
    """The schedules of a record's operator, as ``NUFFT._schedules`` lists them."""
    n, rank = tuple(r["shape"]), r.get("rank", 1)
    long = tuple(_runtime.line_length(2 * k - 1) for k in n)
    entries = rank * (rank + 1) // 2
    narrow = rank > 1 and 4 * entries * math.prod(long) > 16 << 20
    grid = [min((p for p in OCTET if p >= 2 * k - 1), default=0) for k in n]
    budget = r["budget_MiB"] << 20 if "budget_MiB" in r else 32 << 30
    return _schedules.found(
        m,
        r["coils"],
        rank,
        n,
        long,
        storage=2 if narrow else 4,
        has=SCHEDULES[:3] + (("octet",) if rank == 1 else ()) + ("lines",),
        fast=lambda k: rank == 4
        and narrow
        and len(n) == 3
        and k in (0, 2)
        and {*n[:k], *long[k:]} <= _runtime.FAST_LENGTHS,
        # What the timed code did: two of them within an eighth of the budget.
        slots=lambda unit: (2, 1) if unit <= budget // 8 else (1, 2),
        octet_grid=tuple(grid) if len(n) == 3 and all(grid) else None,
    )


def told(r: dict, m) -> float:
    """Predicted seconds for a record."""
    if r["variant"] not in SCHEDULES:
        q, k = _kept_passes(json.dumps(r, sort_keys=True))
        return k * _choices.seconds(q, m)
    name = "lines" if r["variant"] == "units" else r["variant"]
    wanted = name, r.get("splits", 0)
    return next(s.seconds for s in schedules(r, m) if (s.name, s.splits) == wanted)


@functools.cache
def _kept_passes(record: str) -> tuple[list, int]:
    return passes(json.loads(record))


def passes(r: dict) -> tuple[list, int]:
    """The passes of a record's way of running, and how often they run."""
    r, times = dict(r), 1
    if r["variant"] == "plain-each":
        times, r["frames"] = r["frames"], 1
    times *= 2 ** r.get("splits", 0)
    if len(r["shape"]) == 3 and kind(r) == "cuda":
        # A coil at a time, unless said.
        some = r.get("slab", 1)
        times, r["coils"] = times * math.ceil(r["coils"] / some), some
    elif "slab" in r:
        times, r["coils"] = times * math.ceil(r["coils"] / r["slab"]), r["slab"]
    op = cost_cases.made(r)
    name = r["variant"].partition("-")[0]
    return getattr(_counts, name)(op), times


def kind(r: dict) -> str:
    return "cpu" if "cores" in r else "cuda"


def group(r: dict) -> tuple:
    if "draw" in r:
        return r["device"], r["draw"]
    keys = ("device", "case", "shape", "coils", "rank", "frames")
    return tuple(str(r.get(k)) for k in keys)


def fitted(rows: list, raw) -> dict:
    took = np.array([r["ms"] * 1e-3 for r in rows])

    def off(p):
        m = scaled(raw, dict(zip(NAMES, np.exp(p), strict=True)))
        predicted = np.array([told(r, m) for r in rows])
        # A weak pull towards 1: a number no timing speaks about stays there.
        return np.concatenate([np.log(predicted / took), 0.1 * p])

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
        ms = 1e3 * told(r, m)
        ratios.append(ms / r["ms"])
        groups.setdefault(group(r), []).append((r, ms))
        if verbose:
            print(
                f"  {r['case']:16s}{str(r['shape']):16s}{r['coils']:3d} coils "
                f"{r['variant']:10s}{r.get('splits', 0)} {r['ms']:9.2f} ms, "
                f"told {ms:9.2f}, {ms / r['ms']:.2f}"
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
    rows = [r for r in rows if r["variant"] not in ("lines-dx", "default")]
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
