"""Linux CPU affinity and OpenMP wait experiment. Use fresh processes.

See docs/design/cpu-worker-control.md for conditions and reproduction.
"""

import argparse
import ctypes
import json
import os
import threading
import time
from pathlib import Path
from statistics import median

from bench.schedule_named import library
from bench.schedule_reliable import choose
from bench.schedule_score import DATA
from bench.schedule_trial_order import compare, record

MODES = ("shared", "bound", "passive")


def configure(mode):
    # Set before importing torch or initializing the OpenMP pool.
    for name in (
        "OMP_WAIT_POLICY",
        "OMP_PLACES",
        "GOMP_CPU_AFFINITY",
        "GOMP_SPINCOUNT",
    ):
        os.environ.pop(name, None)
    os.environ.update(
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OMP_DYNAMIC="FALSE",
        OMP_PROC_BIND="FALSE" if mode == "shared" else "CLOSE",
    )
    if mode != "shared":
        os.environ["OMP_PLACES"] = "{0},{1},{2},{3}"
    if mode == "passive":
        os.environ["OMP_WAIT_POLICY"] = "PASSIVE"


def team(path):
    lib = ctypes.CDLL(path)
    tids = {}

    @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    def visit(_):
        tids[lib.omp_get_thread_num()] = str(threading.get_native_id())

    lib.GOMP_parallel.argtypes = [
        type(visit),
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    lib.GOMP_parallel.restype = None
    lib.GOMP_parallel(visit, None, 4, 0)
    return [tids[i] for i in range(4)]


def snapshot(tids):
    counters = {
        "se.nr_migrations": 0,
        "nr_voluntary_switches": 0,
        "nr_involuntary_switches": 0,
    }
    masks = {}
    for task in Path("/proc/self/task").iterdir():
        if task.name not in tids:
            continue
        masks[task.name] = sorted(os.sched_getaffinity(int(task.name)))
        fields = {}
        for line in (task / "sched").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() in counters:
                fields[key.strip()] = int(value)
        for key in counters:
            counters[key] += fields[key]
    stats = dict(
        line.split()
        for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines()
    )
    counters.update(
        throttled_usec=int(stats["throttled_usec"]),
        wall_ns=time.perf_counter_ns(),
        cpu_ns=time.process_time_ns(),
    )
    return masks, counters


def capture(path, mode, repeat):
    configure(mode)
    import torch

    torch.set_num_threads(4)
    torch.ones(1024 * 1024).sum()
    with library(path) as context:
        libs = sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "libgomp" in line
            }
        )
        (omp_path,) = libs
        tids = team(omp_path)
        before, start = snapshot(tids)
        expected = [list(range(4))] * 4 if mode == "shared" else [[i] for i in range(4)]
        if sorted(before.values()) != expected:
            raise RuntimeError((before, libs))
        rows = []
        for seed in range(43200, 43328):
            row = record(seed, repeat, dict(context, mode=mode))
            if row:
                rows.append(row)
        after, end = snapshot(tids)
        if before != after or team(omp_path) != tids:
            raise RuntimeError("worker set or affinity changed")
        print(
            json.dumps(
                dict(
                    mode=mode,
                    repeat=repeat,
                    library=Path(omp_path).name,
                    affinity=sorted(before.values()),
                    delta={k: end[k] - v for k, v in start.items()},
                )
            )
        )
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))


def read(mode, i):
    with (DATA / f"cpu-worker-control-{mode}-{i}.jsonl").open(encoding="utf-8") as file:
        header = json.loads(next(file))
        rows = list(map(json.loads, file))
    masks = [list(range(4))] * 4 if mode == "shared" else [[k] for k in range(4)]
    if (header["mode"], header["repeat"], header["affinity"]) != (mode, i, masks):
        raise ValueError("unexpected worker configuration")
    data = {r["case"]["seed"]: r for r in rows}
    if (
        not data
        or len(data) != len(rows)
        or any(
            (r["case"]["mode"], r["case"]["repeat"], r["case"]["threads"])
            != (mode, i, 4)
            for r in rows
        )
    ):
        raise ValueError("unmatched recordings")
    return header, data


def study(mode):
    headers, rows = zip(*(read(mode, i) for i in (0, 1)), strict=True)
    results = []
    for i, source in enumerate(rows):
        comparison = compare(source, rows[1 - i])
        scatter = []
        baseline = []
        for r in source.values():
            times = r["evaluation_ms"][r["shortlist"][0]]
            center = median(times)
            scatter.append(median(abs(t - center) for t in times) / center)
            baseline.append(center)
        results.append(
            dict(
                baseline_ms=median(baseline),
                relative_mad=median(scatter),
                trial_ms=comparison["median_ms"]["isolated"],
                counters=headers[i]["delta"],
                rules={k: v["isolated"] for k, v in comparison["rules"].items()},
            )
        )
    changes = {rule: 0 for rule in ("median", "agreement")}
    for seed in rows[0]:
        a, b = (
            choose(
                {
                    name: r[seed]["trials"]["isolated"][name]
                    for name in r[seed]["shortlist"]
                }
            )
            for r in rows
        )
        for rule in changes:
            changes[rule] += a[rule] != b[rule]
    return dict(products=len(rows[0]), changes=changes, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.library and args.mode and args.repeat is not None:
        capture(args.library, args.mode, args.repeat)
    elif any(v is not None for v in vars(args).values()):
        parser.error("capture requires --library, --mode and --repeat")
    else:
        print(json.dumps({mode: study(mode) for mode in MODES}, indent=2))
