"""Scratch: why radial CG at 256^3 takes 512 MiB more with 8 GB left, and what PyTorch's
growing blocks (expandable_segments) change.   taken_why.py why LEFT | time NAME LEFT"""

import contextlib
import json
import pathlib
import sys
import time

import mrlang as mr
import torch
from card_memory import Taken
from cases import CASES
from taken_twice import extra

ALL, MIB = CASES | extra(), 2**20
MOST = 24  # lines a solve


def ballast(left):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return Taken(torch.cuda.mem_get_info()[0] - left * 2**30 if left else 0)


def why(left):
    from mrlang import _apply, _native, _runtime, _stream

    case = ALL["cg-radial-256x256x256-c6-r4-k24"]
    data = case.data("cuda")
    held = ballast(left)  # noqa: F841
    run, left_to_say = _stream.run, [MOST]

    def told(op, x, run_whole, into=None):
        split = None if op.__dict__.get("_whole") else _stream.find_split(op)
        c = split and _stream.choose(split, x.device)
        if c and not c.whole:

            def each(o, v, out=None):
                y = run_whole(o, v, out=out)
                steps = _apply._plan(o, v.device).steps
                kernels = [
                    (type(s.op).__name__, getattr(s.fn, "form", None)) for s in steps
                ]
                here = out is not None and y.data_ptr() == out.data_ptr()
                say(f"   out {out is not None}, used {here}, {kernels}, "
                    f"calls {dict(_runtime.LINE_CALLS)}")  # fmt: skip
                return y

            say(f"  {op}: slab {c.slab} of {split.count}, into {into is not None}")
            return run(op, x, each, into)
        say(f"  {op}: whole")
        return run(op, x, run_whole, into)

    def say(text):
        if left_to_say[0] > 0:
            print(text, f"[{torch.cuda.memory_allocated() / MIB:.0f} MiB]", flush=True)
        left_to_say[0] -= 1

    cg = _native.cg

    def solve(*args, **how):
        left_to_say[0] = MOST
        print("cg, vectors on the host:", how.get("apart"), args[9:], flush=True)
        return cg(*args, **how)

    _stream.run, _native.cg = told, solve
    for turn in ("first solve", "second solve"):
        torch.cuda.reset_peak_memory_stats()
        if turn[0] == "f":
            r = case.build(data)
        print(turn, flush=True)
        r.apply()
        print("  most", torch.cuda.max_memory_allocated() // MIB, flush=True)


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
        for _ in range(12):
            begun = time.perf_counter()
            x = run.apply()
            torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - begun))
    row = {"case": name, "left": left, "first_ms": round(times[0], 1)}
    row |= {"ms": round(min(times), 1), "middle_ms": round(sorted(times)[6], 1)}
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


if sys.argv[1] == "why":
    why(float(sys.argv[2]))
else:
    timed(sys.argv[2], float(sys.argv[3]))
