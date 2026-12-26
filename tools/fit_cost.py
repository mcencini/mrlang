"""Fit the cost model of the planner (runtime/common/card.h, host.h) to the
timings on record, and check it on those that were set aside.

    PYTHONPATH=src python tools/fit_cost.py [--rows] [--held] [--only processors]
                                            [--write]

``bench/timings.jsonl`` holds one timing a line (``src/tests/bench_choices.py``
writes them).  Lines marked ``held`` are not fitted, and only looked at when asked for:
a formula improved after seeing them needs new ones.  Printed are the numbers
for ``CARD_REACHED`` and ``HOST_REACHED`` of runtime/common/machines.h (what passes
of real operators reach of a machine's raw speeds; ``--write`` puts them there), how
far the predictions are off, and what matters: how often the way that is
predicted fastest is the fastest, and what the others cost in time and memory.
Needs scipy.

Processors (``bench/timings-cpu.jsonl.gz``) are fitted apart, all of them together
(``_host.py``): each process that
timed something there has asked the processor first, and left what it said as a line
of its own (``"case": "machine"``).  A formula that knows what a processor is should
hold for one it has not seen, so each is also judged with numbers fitted to the others.

Positive coefficients for counted features, fitted to relative times, as in
Halide's src/autoschedulers/adams2019 (cost_model_generator.cpp, `loss`).
"""

import argparse
import functools
import json
import math
import pathlib
import re
import statistics

import cost_cases
import numpy as np
from mrlang import _choices, _counts, _host, _runtime, _schedules
from mrlang._call import extension
from scipy.optimize import least_squares

MACHINES = pathlib.Path(__file__).parents[1] / "runtime/common/machines.h"

NAMES = ("memory", "cache", "library", "apart", "lines", "launch", "products")
NAMES += ("fast", "folds", "crossing")
#: Ways of a normal operator off the grid (``bench_choices.py --schedules``).
SCHEDULES = ("sets", "grid", "units")
#: On record, and no choice of the formula: cuFFTDx has a transform rate of its own,
#: and bartorch's pair and octet kernels went on 2026-12-25.
GONE = ("lines-dx", "pairs", "octet", "default")
#: The ways that are predicted.  Matrices, short transforms and whole solves are on
#: record in the same file, with names of their own.
TOLD = (*SCHEDULES, "plain", "plain-each", "lines", "lines-columns", "callbacks")


def schedules(r: dict, m) -> list:
    """The schedules of a record's operator, as ``NUFFT._schedules`` lists them."""
    n, rank = tuple(r["shape"]), r.get("rank", 1)
    long = tuple(_runtime.line_length(2 * k - 1) for k in n)
    narrow = extension().narrow(math.prod(long), rank)  # NUFFT._narrow
    return _schedules.found(
        m,
        r["coils"],
        rank,
        n,
        long,
        storage=2 if narrow else 4,
        fast=lambda k: rank == 4
        and narrow
        and len(n) == 3
        and k in (0, 1, 2)
        and {*n[:k], *long[k:]} <= _runtime.FAST_LENGTHS,
    )


def told(r: dict, m) -> float:
    """Predicted seconds for a record."""
    if r["variant"] not in SCHEDULES:
        q, k = _kept_passes(json.dumps(r, sort_keys=True))
        begun = _choices.seconds([], m, not r["variant"].startswith("plain"))
        return k * _choices.seconds(q, m) + begun
    name = "lines" if r["variant"] == "units" else r["variant"]
    wanted = name, r.get("splits", 0)
    found = [s for s in schedules(r, m) if (s.name, s.splits) == wanted]
    if len(found) == 1:
        return found[0].seconds
    two, one = sorted(found, key=lambda s: -s.slots)
    # The code timed first took two within an eighth of the budget.
    budget = r["budget_MiB"] << 20 if "budget_MiB" in r else 32 << 30
    slots = r.get("slots", 2 if two.held - one.held <= budget // 8 else 1)
    return (two if slots == 2 else one).seconds


@functools.cache
def _kept_passes(record: str) -> tuple[list, int]:
    return passes(json.loads(record))


def passes(r: dict) -> tuple[list, int]:
    """The passes of a record's way of running, and how often they run."""
    r, times = dict(r), 1
    if r["variant"] == "plain-each":
        times, r["frames"] = r["frames"], 1
    times *= 2 ** r.get("splits", 0)
    if len(r["shape"]) == 3 and not cost_cases.columned(r):
        # A coil at a time, unless said.
        some = r.get("slab", 1)
        times, r["coils"] = times * math.ceil(r["coils"] / some), some
    elif "slab" in r:
        times, r["coils"] = times * math.ceil(r["coils"] / r["slab"]), r["slab"]
    op = cost_cases.made(r)
    name = r["variant"].partition("-")[0]
    # Without the card's processors: of kernels that kept no plane in its cache.
    more = (r.get("processors", 0),) if name == "lines" else ()
    return getattr(_counts, name)(op, *more), times


def group(r: dict) -> tuple:
    if "draw" in r:
        return r["device"], r["draw"]
    keys = ("device", "case", "shape", "coils", "rank", "frames")
    return tuple(str(r.get(k)) for k in keys)


def asked(rows: list) -> dict:
    """The processors, by name, process and threads."""
    out, said = {}, {_process(r): r for r in rows if r["case"] == "machine"}

    def table(r: dict, k: str) -> dict:
        return {int(n): v for n, v in r[k].items()}

    def curve(r: dict) -> dict:
        return {float(k) * 2**20: v for k, v in r["moving"].items()}

    for (*process, _), r in said.items():
        alone = said[(*process, 1)]
        out[_process(r)] = _host.of_probes(
            curve(r),
            curve(alone),
            table(r, "line"),
            table(alone, "line"),
            table(r, "across"),
            table(r, "flat"),
            fresh=r["fresh"],
            region=r["small"],
            threads=r["threads"],
            library=r["library"],
            wide="Neoverse" not in r["device"],
        )
    return out


def _process(r: dict) -> tuple:
    return r["device"], r["draw"].partition(".")[0], r["threads"]


def features(r: dict, m: _host.Processor) -> list[float]:
    """The seconds of a record that each number of ``REACHED`` multiplies."""
    of = {k: r[k] for k in r if k not in ("ms", "median_ms", "working_MiB", "threads")}
    of, names = json.dumps(of, sort_keys=True), list(_choices.REACHED["cpu"])
    out = np.zeros(len(names))
    for trips, times in _calls(of, m.threads):
        for i, k in enumerate(names):
            only = dict.fromkeys(names, 0.0) | {k: 1.0}
            out[i] += times * _host.seconds(trips, m, only)
    return list(out)


@functools.cache
def _calls(record: str, threads: int) -> list[tuple[list, int]]:
    r = json.loads(record)
    times = r["items"] if r["variant"].endswith("-each") else 1
    times *= 2 ** len(r["shape"]) if r["variant"] == "sets" else 1
    way = _host.lines if r["variant"].startswith("lines") else _host.plain
    return [
        (way(cost_cases.made(r | {"coils": some}), threads), times * calls)
        for calls, some in _host.groups(r["coils"], r["slab"])
    ]


def fitted_to_processors(rows: list, known: list) -> np.ndarray:
    """What is off within a choice counts in full, what all its ways share 0.4 of
    it: a choice does not depend on that, and shared machines drift."""
    a, took = np.array(known), np.array([r["ms"] * 1e-3 for r in rows])
    numbers = {g: i for i, g in enumerate(dict.fromkeys(map(choice, rows)))}
    at = np.array([numbers[choice(r)] for r in rows])
    size = np.bincount(at)

    def off(p):
        e = np.log(a @ np.exp(p) / took)
        all_ways = (np.bincount(at, e) / size)[at]
        return np.concatenate([e - all_ways, 0.4 * all_ways, 0.03 * p])

    got = least_squares(off, np.zeros(a.shape[1]), loss="soft_l1", f_scale=0.1)
    return np.exp(got.x)


def choice(r: dict) -> tuple:
    return r["device"], r["draw"], r["threads"]


def _planned(r: dict) -> bool:
    """Whether a way to run a volume is one the planner has to choose from: the
    line kernel, or the plain one with as many coils as it would be given."""
    each = 8 * math.prod(r["shape"]) * r.get("rank", 1)
    some = _host.coils_at_once(each, r["coils"], r["threads"])
    return r["variant"] == "lines" or r["slab"] == some


def judged_choices(rows: list, known: list, reached: np.ndarray, verbose: bool):
    """By kind of choice: how often the way predicted fastest is, what it loses in
    time and holds more, by the formula alone and with a trial of close ones."""
    kinds: dict[str, dict] = {}
    for r, k in zip(rows, known, strict=True):
        what = "cartesian" if r["case"] == "subspace" else r["case"]
        told_r = r, float(np.dot(k, reached))
        kinds.setdefault(what, {}).setdefault(choice(r), []).append(told_r)
        if what == "cartesian" and _planned(r):
            kinds.setdefault("volumes", {}).setdefault(choice(r), []).append(told_r)
    for what, groups in sorted(kinds.items()):
        away, lost, tried, more, trials = [], [], [], [], 0
        for found in groups.values():
            away += [abs(math.log(1e3 * t / r["ms"])) for r, t in found]
            if len(found) < 2:
                continue
            best = min((r for r, _ in found), key=lambda r: r["ms"])
            taken = min(found, key=lambda f: f[1])[0]
            near = _choices.near({i: t for i, (_, t) in enumerate(found)})
            trials += len(near) > 1
            lost.append(taken["ms"] / best["ms"] - 1)
            tried.append(min(found[i][0]["ms"] for i in near) / best["ms"] - 1)
            more.append(taken["working_MiB"] - best["working_MiB"])
            if verbose and lost[-1] > 0.1:
                said = [(r["variant"], r["slab"], r["ms"], 1e3 * t) for r, t in found]
                print("   ", choice(taken), taken["shape"], taken["coils"], said)
        if not lost:
            continue
        median, most = np.quantile(away, 0.5), np.quantile(away, 0.9)
        print(
            f"  {what:10s}{len(lost):5d} choices; times off by "
            f"{math.expm1(median):.0%}, nine in ten within {math.expm1(most):.0%}\n"
            f"    formula: right (within 3 %) {np.mean(np.array(lost) <= 0.03):.0%}, "
            f"loses {np.mean(lost):.1%}, at worst {max(lost):.0%}, "
            f"{np.mean(more):+.1f} MiB on average, {max(more):+.0f} at most\n"
            f"    with trials ({trials}): right "
            f"{np.mean(np.array(tried) <= 0.03):.0%}, "
            f"loses {np.mean(tried):.1%}, at worst {max(tried):.0%}"
        )


def kept(table: str, reached: dict, write: bool) -> None:
    """The numbers of a fit, into a table of machines.h if they are to stay."""
    reached = {n: float(f"{v:.3g}") for n, v in reached.items()}
    print(table, reached)
    if not write:
        return
    text = MACHINES.read_text(encoding="utf-8")
    start = text.index(f" {table}{{")
    end = text.index("};", start)
    block = text[start:end]
    for name, value in reached.items():
        block, count = re.subn(
            rf"(/\* {name} \*/) [^,]+,", rf"\g<1> {value:.3g},", block
        )
        assert count == 1, name
    MACHINES.write_text(text[:start] + block + text[end:], encoding="utf-8")


def processors(rows: list, verbose: bool, held_too: bool, write: bool) -> None:
    machines = asked(rows)
    rows = [r for r in rows if r["case"] != "machine"]
    known = [features(r, machines[_process(r)]) for r in rows]

    def of(keep):
        some = [i for i, r in enumerate(rows) if keep(r)]
        return [rows[i] for i in some], [known[i] for i in some]

    fit = of(lambda r: r["split"] != "held")
    reached = fitted_to_processors(*fit)
    names = list(_choices.REACHED["cpu"])
    kept("HOST_REACHED", dict(zip(names, reached, strict=True)), write)
    shipped = np.array(list(_choices.REACHED["cpu"].values()))
    models = sorted({r["device"] for r in rows})
    print("all processors, fitted")
    judged_choices(*fit, reached, verbose)
    for model in models:
        here = of(lambda r, model=model: r["split"] != "held" and r["device"] == model)
        rest = of(lambda r, model=model: r["split"] != "held" and r["device"] != model)
        if here[0] and rest[0]:
            print(f"{model}, with numbers fitted to the others")
            judged_choices(*here, fitted_to_processors(*rest), False)
    held = of(lambda r: r["split"] == "held")
    if held_too and held[0]:
        print("set aside, with the numbers in machines.h")
        judged_choices(*held, shipped, verbose)
        for model in models:
            here = of(
                lambda r, model=model: r["split"] == "held" and r["device"] == model
            )
            if here[0]:
                print(f"{model}, set aside")
                judged_choices(*here, shipped, False)


def fitted(rows: list, raw) -> dict:
    took = np.array([r["ms"] * 1e-3 for r in rows])

    def off(p):
        m = scaled(raw, dict(zip(NAMES, np.exp(p), strict=True)))
        predicted = np.array([told(r, m) for r in rows])
        # A weak pull towards 1, for numbers that few timings speak about.
        return np.concatenate([np.log(predicted / took), 0.1 * p])

    best = None
    for seed in range(6):
        start = np.random.default_rng(seed).normal(size=len(NAMES)) * 0.7
        got = least_squares(off, start, loss="soft_l1", f_scale=0.1)
        if best is None or got.cost < best.cost:
            best = got
    found = dict(zip(NAMES, (float(v) for v in np.exp(best.x)), strict=True))
    # A number no timing speaks about, such as that of the folds, stays as it is.
    said = [told(r, scaled(raw, found)) for r in rows]
    for name in NAMES:
        other = scaled(raw, {**found, name: 2 * found[name]})
        if said == [told(r, other) for r in rows]:
            found[name] = _choices.REACHED["cuda"][name]
    return found


def scaled(raw, reached: dict):
    kept = _choices.REACHED["cuda"]
    _choices.REACHED["cuda"] = reached
    _choices._reached.cache_clear()
    try:
        return _choices._reached(raw, "cuda")
    finally:
        _choices.REACHED["cuda"] = kept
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
    parser.add_argument("--only", choices=("cards", "processors"))
    parser.add_argument("--file", help="other timings than those in bench/")
    parser.add_argument(
        "--held",
        action="store_true",
        help="also judge the timings set aside: once, when nothing changes any more",
    )
    parser.add_argument("--write", action="store_true", help="into machines.h")
    args = parser.parse_args()
    files = [args.file] if args.file else [cost_cases.FILE, cost_cases.PROCESSORS]
    rows = [r for file in files for r in cost_cases.records(file)]
    rows = [r for r in rows if "failed" not in r]
    rows = [r for r in rows if r.get("variant") not in GONE]
    rows = [r for r in rows if "threads" in r or r.get("variant") in TOLD]
    turns = [r for r in rows if "threads" in r]
    if turns and args.only != "cards":
        processors(turns, args.rows, args.held, args.write)
    if args.only == "processors":
        return
    # Processors timed before they were asked first ("cores") tell it nothing.
    rows = [r for r in rows if "threads" not in r and "cores" not in r]
    for device in sorted({r["device"] for r in rows}):
        raw = next((m for n, m in _choices.MACHINES.items() if device in n), None)
        if raw is None:
            print(f"{device}: raw speeds not on record")
            continue
        here = [r for r in rows if r["device"] == device]
        fit = [r for r in here if r.get("split") != "held"]
        held = [r for r in here if r.get("split") == "held"]
        reached = fitted(fit, raw)
        print(device)
        kept("CARD_REACHED", reached, args.write)
        m = scaled(raw, reached)
        print(" fitted")
        judged(fit, m, args.rows)
        if held and args.held:
            print(" set aside")
            judged(held, m, args.rows)


if __name__ == "__main__":
    main()
