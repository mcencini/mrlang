"""Where a case of the benchmark spends its time on a card: every kernel, and the gaps.

    PYTHONPATH=src python bench/by_kernel.py cg-stack-128x256x256-c6-r4 ...
    ... --tune 3=1 --tune 0=256    # mrlang_lines_tune: without transforms, 256 threads

``ms`` are of one iteration, as in bench/round.py; ``idle`` is what lies between the
kernels.  Profiling adds a little to each launch: compare the sum with the round's time.
"""

import argparse
import collections
import json
import pathlib
import re
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import replace

import mrlang as mr
import torch
from cases import CASES
from mrlang import _runtime

RUNS = "kernel", "gpu_memcpy", "gpu_memset"


def short(name: str) -> str:
    """Without the namespace of a unit and the arguments of the function."""
    name = re.sub(r"mrlang_k_\w+?::|mrlang_lines::|\(anonymous namespace\)::", "", name)
    return re.sub(r"\(.*", "", name.removeprefix("void "))[:90]


def grouped(events: list[dict]) -> tuple[list[tuple], float]:
    """``(name, blocks, threads, launches, us)``, the longest first, and the us from the
    first start to the last end in which nothing ran."""
    ran = sorted((e for e in events if e.get("cat") in RUNS), key=lambda e: e["ts"])
    if not ran:
        return [], 0.0
    groups: dict = collections.OrderedDict()
    idle, until = 0.0, ran[0]["ts"]
    for e in ran:
        idle += max(0.0, e["ts"] - until)
        until = max(until, e["ts"] + e["dur"])
        args = e.get("args", {})
        block = tuple(args.get("block", ()))
        key = short(e["name"]), block, args.get("shared memory", 0)
        blocks = 1
        for n in args.get("grid", ()):
            blocks *= n
        was = groups.get(key, (0, 0, 0.0))
        groups[key] = max(was[0], blocks), was[1] + 1, was[2] + e["dur"]
    rows = [(k[0], g[0], k[1], g[1], g[2]) for k, g in groups.items()]
    return sorted(rows, key=lambda r: -r[-1]), idle


def waits(events: list[dict]) -> list[tuple]:
    """``(us, before, after)``: where nothing ran, the longest first."""
    ran = sorted((e for e in events if e.get("cat") in RUNS), key=lambda e: e["ts"])
    found, last = collections.Counter(), None
    for e in ran:
        if last and e["ts"] > last["ts"] + last["dur"]:
            pair = short(last["name"]), short(e["name"])
            found[pair] += e["ts"] - last["ts"] - last["dur"]
        if not last or e["ts"] + e["dur"] > last["ts"] + last["dur"]:
            last = e
    return [(us, *pair) for pair, us in found.most_common()]


def recorded(run) -> list[dict]:
    """What a card did in ``run()``."""
    kinds = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[kinds.CPU, kinds.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as work:
        trace = pathlib.Path(work) / "trace.json"
        prof.export_chrome_trace(str(trace))
        return json.loads(trace.read_text())["traceEvents"]


def report(name: str, events: list[dict], iters: int = 1, first: int = 0) -> None:
    """The longest kernels and gaps, ms of one of ``iters`` iterations."""
    rows, idle = grouped(events)
    each = 1e-3 / iters
    total = sum(r[-1] for r in rows) + idle
    print(f"== {name}: {total * each:.2f} ms, {idle * each:.2f} of them idle")
    for kernel, blocks, block, times, us in rows[: first or None]:
        if us > 0.005 * total:
            shape = f"up to {blocks:5d} blocks of {'x'.join(map(str, block))}"
            took = f"{us * each:8.3f} ms {times / iters:7.1f} x"
            print(f"{took} {us / times:8.1f} us, {shape}  {kernel}")
    for us, before, after in waits(events):
        if us > 0.005 * total:
            print(f"{us * each:8.3f} ms idle from {before[:40]} to {after[:40]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=sorted(CASES), metavar="case")
    parser.add_argument("--tune", action="append", default=[], metavar="WHAT=VALUE")
    parser.add_argument("--first", type=int, default=0, help="only so many kernels")
    parser.add_argument("--coils", type=int, help="so many, and not the case's")
    args = parser.parse_args()
    for asked in args.tune:
        what, value = map(int, asked.split("="))
        for lib in _runtime.line_libraries():
            if lib.mrlang_lines_tune(what, value) < 0:
                parser.error(f"the kernels refuse {asked}")
    for name in args.cases:
        case = CASES[name]
        if args.coils:
            case = replace(case, coils=args.coils)
        data = case.data("cuda")
        # In the case's budget, as bench/round.py runs it.
        given = mr.memory(budget=case.budget) if case.budget else nullcontext()
        with given:
            run = case.build(data)
            for _ in range(2):
                run.apply()
            torch.cuda.synchronize()
            events = recorded(run.apply)
        report(case.name, events, case.iters, args.first)
        sys.stdout.flush()
        del run, data
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
