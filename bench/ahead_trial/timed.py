"""Scratch: timed.py time NAME LEFT KEEP: a case of bench/cases.py, ms of the whole solve."""

import contextlib
import json
import pathlib
import sys
import time

import mrlang as mr
import torch
from card_memory import Taken
from cases import CASES

ALL, MIB = CASES, 2**20


def ballast(left):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return Taken(torch.cuda.mem_get_info()[0] - left * 2**30 if left else 0)


def timed(name, left):
    case = ALL[name]
    data = case.data("cuda")
    held = ballast(left)  # noqa: F841
    budget = mr.memory(budget=case.budget) if case.budget else contextlib.nullcontext()
    with budget:
        run = case.build(data)
        run.apply()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times, x = [], None
        for _ in range(20):
            begun = time.perf_counter()
            x = run.apply()
            torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - begun))
    row = {"case": name, "left": left, "first_ms": round(times[0], 1)}
    row |= {"ms": round(min(times), 1), "middle_ms": round(sorted(times)[10], 1)}
    row["used"] = torch.cuda.max_memory_allocated() // MIB
    row["taken"] = torch.cuda.max_memory_reserved() // MIB
    if len(sys.argv) > 4:  # the image of the code before
        kept = pathlib.Path(sys.argv[4]) / f"{name}-{left:g}.pt"
        if kept.exists():
            was = torch.load(kept).to(x.device)
            row["apart"] = float((x - was).norm() / was.norm())
        else:
            torch.save(x.cpu(), kept)
    row["error"] = run.error(x) if run.error else None
    print(json.dumps(row), flush=True)


timed(sys.argv[2], float(sys.argv[3]))
