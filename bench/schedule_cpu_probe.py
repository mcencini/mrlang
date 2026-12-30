"""Paired CPU control for #412. Uses NumPy >= 2, never dispatches MRLang.

python -m bench.schedule_cpu_probe --rounds 7 > control.jsonl

The same eight independent weighted FFT round trips in two traversal orders.
One completes each part before the next, the other sweeps all local parts
at each stage. The arrays and calls are identical. A single part per worker
is a negative control. The nominal cap refers to one image, not total traffic.
"""

import argparse
import json
import platform
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from bench.schedule_boundaries import probes
from bench.schedule_cpu_target import changes, current, groups, throttling


def run(case, rounds, seed):
    if rounds < 2 or case.parts % case.workers or case.images != 1:
        raise ValueError("need repeated rounds and equal single-image partitions")
    group = case.parts // case.workers
    rng = np.random.default_rng(seed)
    dtype = np.float32 if case.scalar_bytes == 4 else np.float64
    real = rng.standard_normal((case.parts, *case.shape, 2), dtype=dtype)
    x = real.view(np.complex64 if dtype == np.float32 else np.complex128)[..., 0]
    weight = rng.random(case.shape, dtype=dtype)
    work = np.empty_like(x)
    out = np.empty_like(x)
    axes = tuple(range(len(case.shape)))

    def forward(i):
        np.fft.fftn(x[i], axes=axes, out=work[i])

    def multiply(i):
        np.multiply(work[i], weight, out=work[i])

    def backward(i):
        np.fft.ifftn(work[i], axes=axes, out=out[i])

    def execute(start, local):
        indices = range(start, start + group)
        if local:
            for i in indices:
                forward(i)
                multiply(i)
                backward(i)
        else:
            for stage in (forward, multiply, backward):
                for i in indices:
                    stage(i)
        return threading.get_ident()

    order = random.Random(seed)
    pairs, participants, process = [], [], []
    paths = groups()
    with ThreadPoolExecutor(max_workers=case.workers) as pool:

        def once(local):
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            jobs = [pool.submit(execute, i, local) for i in range(0, case.parts, group)]
            threads = [job.result() for job in jobs]
            wall = time.perf_counter_ns() - start
            used = time.process_time_ns() - cpu
            return wall / 1e6, used / 1e6, len(set(threads))

        once(False)
        baseline = out.copy()
        once(True)
        if not np.isfinite(out).all() or not np.array_equal(baseline, out):
            raise ValueError("traversals disagree or output is nonfinite")
        del baseline
        first = order.choice([False, True])
        before = throttling(paths)
        for i in range(rounds):
            local = first if i % 2 == 0 else not first
            a, b = once(local), once(not local)
            a, b = (a, b) if local else (b, a)
            pairs.append((a[0], b[0]))
            process.append((a[1], b[1]))
            participants.append((a[2], b[2]))
        after = throttling(paths)

    ratios = [a / b for a, b in pairs]
    center = statistics.median(ratios)
    return {
        "backend": "numpy",
        "numpy": np.__version__,
        "system": platform.system(),
        "kind": case.kind,
        "workers": case.workers,
        "parts": case.parts,
        "shape": case.shape,
        "nominal_bytes": case.nominal_bytes,
        "target_bytes": case.target_bytes,
        "cap_bytes": case.cap_bytes,
        "relation": case.relation,
        "seed": seed,
        "first_local": first,
        "local_sweep_ms": pairs,
        "process_ms": process,
        "participating_threads": participants,
        "throttling": changes(before, after) if paths == groups() else None,
        "median_ratio": center,
        "mad_ratio": statistics.median(abs(v - center) for v in ratios),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=412)
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument("--cache-kib", type=int)
    sizing.add_argument(
        "--host-l2",
        action="store_true",
        help="size probes by queried L2 domain capacity",
    )
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    cache = args.cache_kib * 1024 if args.cache_kib is not None else None
    target = current()
    if args.host_l2:
        cache = target["cache_bytes"]["value"]
        if cache is None:
            parser.error("no complete uniform L2 information for this affinity")
    cases = list(probes(cache_bytes=cache))
    random.Random(args.seed).shuffle(cases)
    for probe in cases:
        if args.reverse:
            probe = replace(probe, shape=probe.shape[::-1])
        row = run(probe, args.rounds, args.seed)
        row["cpu_target"] = target
        row["sizing"] = "host_l2" if args.host_l2 else "explicit" if cache else "fixed"
        row["cache_bytes"] = cache
        print(json.dumps(row), flush=True)
