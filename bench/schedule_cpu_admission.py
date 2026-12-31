"""Fresh CPU development grids. Measure admission of serial traversal to CG trials."""

import argparse
import json
import math
import random
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench.schedule_cpu_distribution import PREFIX, capture
from bench.schedule_cpu_waits import environment
from bench.schedule_regret import _median
from bench.schedule_resources import integer
from bench.schedule_score import DATA

SHAPES = ((48, 80), (8, 20, 24), (96, 144), (12, 32, 36))
WAYS = {
    "coils": 4,
    "two": 2,
    "serial": 1,
    "axiswise": 4,
    "two axis": 2,
    "serial axis": 1,
}
MORE = 12


def cases(repeat):
    order = [
        (s, c, 9700 + 2 * i + j)
        for i, s in enumerate(SHAPES)
        for j, c in enumerate((4, 8))
    ]
    random.Random(971).shuffle(order)
    return order[::-1] if repeat else order


def select(report):
    """Match the formula graph, number of transforms and ordered reduction."""
    if (
        report["decision"] != "formula"
        or not report["selected"]
        or not report["selected"].endswith(" / coils")
    ):
        return None
    graph = report["selected"].removesuffix(" / coils")
    ways = {}
    for key in WAYS:
        options = [c for c in report["candidates"] if c["name"] == graph + " / " + key]
        if len(options) != 1 or options[0]["state"] != "eligible":
            return None
        plan = options[0]
        if any(
            not integer(plan.get(k)) or plan[k] < 0
            for k in ("launches", "moved_bytes", "work_bytes")
        ):
            return None
        ways[key] = plan
    for key, plan in ways.items():
        if any(plan[k] != ways["coils"][k] for k in ("launches", "moved_bytes")):
            return None
        if plan["work_bytes"] != WAYS[key] * ways["serial"]["work_bytes"]:
            return None
    return ways


def collect(compiler, repeat):
    start = perf_counter_ns()
    import torch
    from mrlang import _runtime

    meta, probe = environment(compiler)
    startup = perf_counter_ns() - start
    library = Path(_runtime.cpu_lines()._name)
    build = json.loads((library.parent / "admission.json").read_text())
    if (
        probe
        or len(meta["cpus"]) != 4
        or meta["wait"] != "PASSIVE"
        or build["compiler"] != compiler
        or build["library_bytes"] != library.stat().st_size
    ):
        raise ValueError("use a matching clean build and four CPU workers")
    with torch.no_grad():
        for case in cases(repeat):
            data = capture(*case, repeat, select, additional=MORE)
            print(
                json.dumps(
                    dict(**meta, **data, build=build, startup_ns=startup),
                    allow_nan=False,
                ),
                flush=True,
            )


def verify(row):
    """Refuse inconsistent shape, graph, resource or timing evidence."""
    plans = row["plans"]
    if set(plans) != set(WAYS):
        raise ValueError("incomplete trial set")
    check = select(
        dict(
            decision="formula",
            selected=plans["coils"]["name"],
            candidates=list(plans.values()),
        )
    )
    if check != plans or plans["serial"]["work_bytes"] != 8 * math.prod(row["shape"]):
        raise ValueError("inconsistent plans or workspace")
    if set(row["solves_ms"]) != set(WAYS) or set(row["errors"]) != set(WAYS):
        raise ValueError("incomplete solve set")
    for key in WAYS:
        seq = row["solves_ms"][key]
        _median(seq)
        if len(seq) != PREFIX + MORE or not 0 <= row["errors"][key] < 2e-5:
            raise ValueError("invalid trial, evaluation or reference error")
    build = row["build"]
    if (
        build["compiler"] != row["compiler"]
        or not build["version"]
        or any(
            not integer(v) or v < 1
            for v in (build["build_ns"], build["library_bytes"], row["startup_ns"])
        )
    ):
        raise ValueError("missing build or startup costs")
    _median([row["discovery_ms"]])


def screen(plans, budget):
    """Model the planner's transient-workspace limit on the six known ways."""
    if not integer(budget) or budget < 0:
        raise ValueError("use a non-negative workspace allowance")
    return tuple(k for k in WAYS if plans[k]["work_bytes"] <= budget)


def choose(samples, names):
    """Only warm trial solves vote. Preserve the formula on a tie."""
    return min(names, key=lambda k: _median(samples[k][1:PREFIX]))


def order(rank, serial_scale=1.0, axis_scale=1.0):
    """Previous six-call medians on four CPUs, interpolated for two owners."""
    serial, axis = {2: (0.730, 1.150), 3: (0.9855, 1.402)}[rank]

    def score(key):
        owner = {4: 1.0, 2: 0.5, 1: 0.0}[WAYS[key]]
        return (owner + (1.0 - owner) * serial * serial_scale) * (
            axis * axis_scale if "axis" in key else 1.0
        )

    return ("coils", *sorted(list(WAYS)[1:], key=score)[:2])


def portfolios(rank):
    yield "exclude serial", ("coils", "two", "axiswise")
    yield "admit serial", ("coils", "two", "serial")
    yield "diverse", ("coils", "two axis", "serial")
    for serial in (0.75, 1.0, 1.25):
        for axis in (0.75, 1.0, 1.25):
            yield f"calibrated {serial} {axis}", order(rank, serial, axis)


def cost(row, names):
    """The first four baseline solves are useful work, rivals are trial costs."""
    samples = row["solves_ms"]
    winner = choose(samples, names)
    startup = row["discovery_ms"] + sum(samples["coils"][:PREFIX])
    extra = sum(sum(samples[k][:PREFIX]) for k in names if k != "coils")
    evaluation = {k: sum(samples[k][PREFIX:]) for k in WAYS}
    baseline = evaluation["coils"]
    return dict(
        winner=winner,
        trial_ms=extra,
        best_ratio=min(evaluation[k] for k in names) / min(evaluation.values()),
        ratio=evaluation[winner] / baseline,
        charged=(startup + extra + evaluation[winner]) / (startup + baseline),
        launch_charged=(row["startup_ns"] / 1e6 + startup + extra + evaluation[winner])
        / (row["startup_ns"] / 1e6 + startup + baseline),
    )


def summary(rows, names):
    outcomes = [cost(r, names) for r in rows]
    return dict(
        names=names,
        count=len(rows),
        wins=sum(o["charged"] < 1 for o in outcomes),
        warm_wins=sum(o["ratio"] < 1 for o in outcomes),
        selected={k: sum(o["winner"] == k for o in outcomes) for k in names},
        **{
            k: median(o[k] for o in outcomes)
            for k in ("ratio", "charged", "launch_charged", "best_ratio", "trial_ms")
        },
    )


def fixed(rows):
    """Compare direct binding without timing or using evaluation samples."""
    ratios = {}
    for key in (*WAYS, "up to 4096"):
        paid = []
        rerun = []
        for r in rows:
            arm = key
            if key == "up to 4096":
                arm = "serial" if math.prod(r["shape"]) <= 4096 else "coils"
            a, b = (r["solves_ms"][k] for k in (arm, "coils"))
            lookup = r["discovery_ms"]
            paid.append((lookup + sum(a)) / (lookup + sum(b)))
            rerun.append(sum(a[PREFIX:]) / sum(b[PREFIX:]))
        ratios[key] = dict(
            charged=median(paid), ratio=median(rerun), wins=sum(t < 1 for t in paid)
        )
    return ratios


def cliffs(row):
    """Retain a feasible traversal as the allowed owner count falls."""
    plans = row["plans"]
    base = plans["serial"]["work_bytes"]
    boundaries = {}
    for n in (1, 2, 4):
        for limit in (n * base - 1, n * base):
            allowed = screen(plans, limit)
            boundaries[limit] = dict(
                available=allowed, fallback=next(iter(allowed), None)
            )
    return boundaries


def overall(rows):
    return dict(
        direct=fixed(rows),
        policies={key: summary(rows, names) for key, names in list(portfolios(2))[:3]},
        startup_s={
            f"{r['compiler']} {r['repeat']}": r["startup_ns"] / 1e9 for r in rows
        },
        median_discovery_ms=median(r["discovery_ms"] for r in rows),
        max_error=max(max(r["errors"].values()) for r in rows),
    )


def report(rows):
    groups = {}
    builds = {}
    keys = {}
    for row in rows:
        verify(row)
        build = row["compiler"]
        if (
            row["wait"] != "PASSIVE"
            or len(set(row["cpus"])) != 4
            or not row["library"]
            or not row["runtime"]
        ):
            raise ValueError("inconsistent runtime")
        meta = (row["build"], row["library"])
        if builds.setdefault(build, meta) != meta:
            raise ValueError("mixed libraries")
        if keys.setdefault(row["seed"], row["plans"]) != row["plans"]:
            raise ValueError("unmatched transformations")
        groups.setdefault((build, row["repeat"]), []).append(row)
    if set(groups) != {(c, r) for c in ("clang++", "g++") for r in (0, 1)}:
        raise ValueError("missing comparison")
    if (
        len(
            {
                (r["torch"], r["wait"], r["fft"], r["runtime"], tuple(r["cpus"]))
                for r in rows
            }
        )
        != 1
        or len({b[1] for b in builds.values()}) != 2
    ):
        raise ValueError("mixed runtime or duplicate compiler build")
    for (_, rep), group in groups.items():
        if [(tuple(r["shape"]), r["coils"], r["seed"]) for r in group] != cases(
            rep
        ) or len({r["startup_ns"] for r in group}) != 1:
            raise ValueError("missing, reordered or mixed process")
    results = {}
    for compiler in builds:
        for rank in (2, 3):
            subset = [
                r for r in rows if r["compiler"] == compiler and len(r["shape"]) == rank
            ]
            all_sets = [
                summary(subset, ("coils", *pair))
                for pair in combinations(list(WAYS)[1:], 2)
            ]
            results[f"{compiler} {rank}D"] = dict(
                direct=fixed(subset),
                boundaries={math.prod(r["shape"]): cliffs(r) for r in subset},
                policies={
                    key: summary(subset, names) for key, names in portfolios(rank)
                },
                exhaustive=all_sets,
            )
    return {"by_build": results, "overall": overall(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", choices=("g++", "clang++"))
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.compiler is None and args.repeat is None:
        path = args.archive or DATA / "cpu-admission.jsonl"
        print(
            json.dumps(
                report([json.loads(s) for s in path.read_text().splitlines()]),
                indent=2,
                allow_nan=False,
            )
        )
    elif args.compiler is None or args.repeat is None or args.archive:
        parser.error("collect with --compiler and --repeat only")
    else:
        collect(args.compiler, args.repeat)
