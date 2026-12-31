"""Hold the FFT graph fixed while varying coil ownership and output waits."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench.schedule_cpu_distribution import MORE, PREFIX, capture, pair
from bench.schedule_cpu_waits import BATCH, cases, collect, environment, validate
from bench.schedule_regret import _median
from bench.schedule_resources import integer
from bench.schedule_score import DATA

LONG = 48
TURNS = ("coils", "serial", "parked", "axiswise")
WAYS = (*TURNS, "passes")


def select(report):
    ways = pair(report)
    if ways is None:
        return None
    rule = ways["coils"]
    graph = rule["name"].removesuffix(" / coils")
    for owner in TURNS[1:]:
        options = [
            c
            for c in report["candidates"]
            if c["name"] == graph + " / " + owner and c["state"] == "eligible"
        ]
        if len(options) != 1:
            return None
        plan = options[0]
        if (
            not integer(plan["work_bytes"])
            or any(plan[k] != rule[k] for k in ("launches", "moved_bytes"))
            or not 0 <= plan["work_bytes"] <= rule["work_bytes"]
        ):
            return None
        ways[owner] = plan
    return {k: ways[k] for k in WAYS}


def verify(row):
    if row["batch"] == LONG and not row["probe"] and len(row["cpus"]) == 4:
        validate(row, WAYS, select, LONG)
    else:
        validate(row, WAYS, select)
    if not row["probe"]:
        return
    shape, coils = row["shape"], row["coils"]
    checks = BATCH * coils * math.prod(shape[:-2]) * math.ceil(shape[-2] / 32)
    for k in TURNS:
        axes = len(shape) if k == "axiswise" else 1
        for b in row["runs"][k]:
            if (
                b["checks"] != checks
                or b["transforms"] != 2 * BATCH * coils * axes
                or b["fft_bytes"] != 32 * BATCH * coils * math.prod(shape) * axes
                or b["scratch_requested"]
                != row["runs"]["coils"][0]["scratch_requested"]
                or b["callbacks"] != BATCH * (1 if k == "serial" else 4)
                or (k == "serial" and b["stalls"])
            ):
                raise ValueError("unmatched FFT or synchronization control")


def solve_report(samples, controls):
    """Match the two retained public CG operators to the long-call controls."""

    def key(r):
        return r["compiler"], r["seed"], r["repeat"]

    match = {key(r): r for r in controls if r["batch"] == LONG}
    ratios = {2: [], 3: []}
    for r in samples:
        ref = match.pop(key(r), None)
        if ref is None or any(
            r[k] != ref[k]
            for k in (
                "library",
                "runtime",
                "cpus",
                "shape",
                "coils",
                "torch",
                "fft",
                "wait",
            )
        ):
            raise ValueError("different solve control")
        methods = ("coils", "serial")
        if any(set(r[k]) != set(methods) for k in ("plans", "errors", "solves_ms")):
            raise ValueError("missing solve")
        times = {}
        _median([r["discovery_ms"]])
        for method in methods:
            seq = r["solves_ms"][method]
            if (
                r["plans"][method] != ref["plans"][method]
                or not 0 <= r["errors"][method] < 2e-5
                or len(seq) != PREFIX + MORE
            ):
                raise ValueError("invalid solve comparison")
            _median(seq)
            times[method] = sum(seq[PREFIX:])
        ratios[len(r["shape"])].append(times["serial"] / times["coils"])
    if match:
        raise ValueError("incomplete solve comparison")
    return {
        f"{dim}D CG": dict(
            ratio=median(xs), faster=sum(x < 1 for x in xs), count=len(xs)
        )
        for dim, xs in ratios.items()
    }


def report(rows):
    """Match controls before summarizing clean paired times and probe counts."""
    solves_data = [r for r in rows if "solves_ms" in r]
    rows = [r for r in rows if "solves_ms" not in r]
    groups = {}
    libraries = {}
    plans = {}
    if len({(r["runtime"], r["torch"], r["fft"], r["wait"]) for r in rows}) != 1:
        raise ValueError("inconsistent runtime")
    for row in rows:
        verify(row)
        build = (row["compiler"], row["probe"])
        lib = row["library"]
        if not lib or libraries.setdefault(build, lib) != lib:
            raise ValueError("inconsistent library")
        key = (tuple(row["shape"]), row["coils"], row["seed"])
        if plans.setdefault(key, row["plans"]) != row["plans"]:
            raise ValueError("control graph mismatch")
        groups.setdefault(
            (tuple(row["cpus"]), *build, row["repeat"], row["batch"]), []
        ).append(row)
    if len(groups) != 16 or len(set(libraries.values())) != 3:
        raise ValueError("incomplete builds")
    result = {}
    for cpus in ((0, 1), (0, 1, 2, 3)):
        builds = [
            ("g++", False, BATCH),
            ("clang++", False, BATCH),
            ("clang++", True, BATCH),
        ]
        if len(cpus) == 4:
            builds.extend([("g++", False, LONG), ("clang++", False, LONG)])
        for compiler, probe, batch in builds:
            samples = []
            for rep in (0, 1):
                group = groups.get((cpus, compiler, probe, rep, batch), [])
                if [(tuple(r["shape"]), r["coils"], r["seed"]) for r in group] != cases(
                    rep
                ):
                    raise ValueError("incomplete or reordered comparison")
                samples.extend(group)
            for dim in (2, 3):
                subset = [r for r in samples if len(r["shape"]) == dim]
                label = f"{len(cpus)} CPUs {compiler} {dim}D x{batch}" + (
                    " probe" if probe else ""
                )
                result[label] = summary(subset, probe)
    result.update(solve_report(solves_data, rows))
    return result


def summary(rows, probe):
    def elapsed(row, k):
        return median(b["ns"] for b in row["runs"][k])

    out = {}
    for k in WAYS:
        if probe:
            blocks = [b for r in rows for b in r["runs"][k]]
            out[k] = dict(
                wait_fraction=median(b["wait_ns"] / b["busy_ns"] for b in blocks),
                stalls=sum(b["stalls"] for b in blocks),
            )
        else:
            ratios = [elapsed(r, k) / elapsed(r, "coils") for r in rows]
            out[k] = dict(
                ratio=median(ratios), faster=sum(r < 1 for r in ratios), count=len(rows)
            )
    return out


def serial_pair(report):
    plans = select(report)
    if plans is not None:
        return {k: plans[k] for k in ("coils", "serial")}


def solves(compiler, repeat):
    import torch

    meta, take = environment(compiler)
    if len(meta["cpus"]) != 4 or take:
        raise ValueError("use four CPUs and a clean build")
    with torch.no_grad():
        for case in cases(repeat):
            print(
                json.dumps(
                    dict(**meta, **capture(*case, repeat, serial_pair)), allow_nan=False
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--compiler", choices=("clang++", "g++"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--long", action="store_true")
    group.add_argument("--cg", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.repeat is None and args.compiler is None and not args.long and not args.cg:
        archive = args.archive or DATA / "cpu-batch.jsonl"
        print(
            json.dumps(
                report([json.loads(line) for line in archive.read_text().splitlines()]),
                indent=2,
                allow_nan=False,
            )
        )
    elif args.repeat is None or args.compiler is None or args.archive is not None:
        parser.error("collection needs --compiler and --repeat only")
    elif args.cg:
        solves(args.compiler, args.repeat)
    else:
        collect(args.repeat, args.compiler, select, LONG if args.long else BATCH)
