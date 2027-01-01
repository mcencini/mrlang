"""One fixed #151 protocol and direction per process, comparing two builds.

Use the same copy of one_kernel.py, PyTorch and compiler flags on each.
Keep the reference directory outside either checkout. Device peaks include
PyTorch allocations. Supplement them with a driver allocation trace.
"""

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mrlang as mr
import torch

from bench import one_kernel


def protocol(index):
    # Each protocol starts from independent fixed generators. In particular
    # constructing another case must not alter a phase or sampling mask.
    torch.manual_seed(151)
    one_kernel.g.manual_seed(0)
    for i, (name, make) in enumerate(one_kernel.cases()):
        if i == index:
            return name, make()
    raise ValueError(f"unknown protocol {index}")


def measure(op, x, repeat, *, capture_first=None):
    card = x.is_cuda
    if card:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times, allocated, reserved = [], [], []
    for _ in range(repeat + 1):
        if card:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        result = op(x)
        if card:
            torch.cuda.synchronize()
        times.append(time.perf_counter_ns() - start)
        if card:
            allocated.append(torch.cuda.max_memory_allocated())
            reserved.append(torch.cuda.max_memory_reserved())
        if len(times) == 1 and capture_first is not None:
            capture_first(result)
        if len(times) <= repeat:
            del result
    return result, dict(
        cold_ns=times[0],
        warm_ns=times[1:],
        median_ns=statistics.median(times[1:]),
        allocated=allocated,
        reserved=reserved,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def compare(key, y, stats, base):
    if base["key"] != key:
        raise ValueError("protocol, workload or device changed")
    old = base["stats"]
    ref = base["output"]
    if ref.shape != y.shape or ref.dtype != y.dtype:
        raise ValueError("output shape or dtype changed")
    residue = (y - ref).norm() / ref.norm().clamp_min(1e-20)
    if not torch.isfinite(residue):
        raise ValueError("nonfinite comparison")
    stats["relative"] = float(residue)
    stats["warm_ratio"] = stats["median_ns"] / old["median_ns"]
    stats["cold_ratio"] = stats["cold_ns"] / old["cold_ns"]
    for field in ("allocated", "reserved"):
        if old[field]:
            stats[field + "_delta"] = max(stats[field]) - max(old[field])
    stats["rss_delta_kib"] = stats["rss_kib"] - old["rss_kib"]
    stats["base"] = old["sha"]
    stats["base_plan"] = old["plan"]
    stats["base_composed"] = old["composed"]
    if not stats["relative"] <= key["tol"]:
        raise ValueError("output outside reference tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--case", type=int, help="omit for all cases and directions")
    parser.add_argument("--direction", choices=("A", "H", "N"))
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--budget")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", type=Path)
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("need at least one warm run")
    if (args.case is None) != (args.direction is None):
        parser.error("give both case and direction, or neither")
    if args.case is None:
        directory = args.save or args.compare
        if args.save:
            directory.mkdir(parents=True, exist_ok=True)
        failures = []
        for i, (name, _) in enumerate(one_kernel.cases()):
            for direction in ("A", "H", "N"):
                cmd = [
                    sys.executable,
                    "-m",
                    "bench.encoding_replay",
                    "--case",
                    str(i),
                    "--direction",
                    direction,
                    "--device",
                    args.device,
                    "--repeat",
                    str(args.repeat),
                    "--save" if args.save else "--compare",
                    str(directory / f"{i}-{direction}.pt"),
                ]
                if args.budget:
                    cmd.extend(["--budget", args.budget])
                if subprocess.run(cmd, check=False).returncode:
                    failures.append((name, direction))
        if failures:
            raise SystemExit(f"failed protocol calls: {failures}")
        return
    name, a = protocol(args.case)
    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    key = dict(
        name=name,
        direction=args.direction,
        hardware=hardware,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        jit=os.getenv("MRLANG_JIT"),
        halves=os.getenv("MRLANG_HALVES"),
        workers=torch.get_num_threads(),
        budget=args.budget,
        repeat=args.repeat,
        source=hashlib.sha256(Path(one_kernel.__file__).read_bytes()).hexdigest(),
        tol=0.04 if "radial" in name or "fingerprinting" in name else 1e-4,
    )
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    stats = dict(
        sha=sha,
        composed=os.getenv("MRLANG_COMPOSED"),
    )
    try:
        with mr.memory(budget=args.budget), torch.no_grad():
            a = a.to(device)
            op = a if args.direction == "A" else getattr(a, args.direction)
            x = torch.randn(
                op.ishape,
                dtype=torch.complex64,
                generator=torch.Generator().manual_seed(151),
            ).to(device)
            y, values = measure(op, x, args.repeat)
            stats.update(values)
            stats["in_shape"] = list(x.shape)
            stats["out_shape"] = list(y.shape)
            stats["plan"] = op.plan(args.device)
            y = y.cpu()
        if not torch.isfinite(y).all():
            raise ValueError("nonfinite output")
        if args.save:
            with args.save.open("xb") as file:
                torch.save(dict(key=key, stats=stats, output=y), file)
        else:
            compare(
                key,
                y,
                stats,
                torch.load(args.compare, map_location="cpu", weights_only=True),
            )
    except Exception as error:
        stats["failure"] = str(error)
        raise
    finally:
        print(json.dumps(dict(**key, **stats), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
