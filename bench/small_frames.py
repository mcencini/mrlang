"""Slices excited together, lines to images: what a frame costs on a card.

    python bench/small_frames.py --case mb1mm [--frames 12,60,240]

The product with slice GRAPPA from the acquired lines alone: every kernel of it and
the gaps between them, the wall time with and without waiting for each frame, and how
long PyTorch and a wait take around nothing.  Then ``mr.series`` for so many frames
from host memory to images there, and what each of its stages takes, in ms a frame:
stages overlap, so the longest is the least that the series can take.
"""

import argparse
import collections
import functools
import json
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("bench", "src/tests", "tools")]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import MULTIBAND  # noqa: E402
from mrlang import _files  # noqa: E402
from series import lines_alone, made  # noqa: E402


def wall(f, wait, repeats=200):
    """ms a call, the card waited for after each or only after the last."""
    f()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        f()
        if wait:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return round(1e3 * (time.perf_counter() - start) / repeats, 4)


def kernels(f, repeats=20):
    """us a call in each kernel and copy, their launches, and us with none running
    between the first and the last."""
    kinds = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[kinds.CPU, kinds.CUDA]) as prof:
        for _ in range(repeats):
            f()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as work:
        trace = pathlib.Path(work) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    ran = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    ran.sort(key=lambda e: e["ts"])
    took, launches, idle, until = collections.Counter(), collections.Counter(), 0, 0
    for e in ran:
        name = e["name"][:70]
        took[name] += e["dur"] / repeats
        launches[name] += 1 / repeats
        idle += max(0, e["ts"] - until) if until else 0
        until = max(until, e["ts"] + e["dur"])
    rows = {k: [round(launches[k], 2), round(us, 2)] for k, us in took.most_common(12)}
    return {"kernels": rows, "busy_us": round(sum(took.values()), 1)} | {
        "idle_us": round(idle / repeats, 1)
    }


def stages(spent):
    """The stages of ``mr.series``, each timed where it runs."""
    owners = (
        (_files._Frames, "_several"),
        (_files._Frames, "bring"),
        (_files._Back, "host"),
        (_files, "_write"),
    )
    before = [getattr(owner, name) for owner, name in owners]

    def watched(step, name):
        def run(*given):
            start = time.perf_counter()
            got = step(*given)
            spent[name] += 1e3 * (time.perf_counter() - start)
            return got

        return run

    for (owner, name), step in zip(owners, before, strict=True):
        setattr(owner, name, watched(step, name))
    return lambda: [setattr(o, n, s) for (o, n), s in zip(owners, before, strict=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=MULTIBAND, default="mb1mm")
    parser.add_argument("--frames", default="12,60,240")
    a = parser.parse_args()
    card = torch.device("cuda")
    with card:
        calibrated, y, image = made(a.case, "slice")
        calibrated, y = lines_alone(calibrated, y)
        A = calibrated()
    off = float((A(y) - image).norm() / image.norm())
    print(json.dumps({"case": a.case, "error": round(off, 4)}), flush=True)
    few = y.new_zeros(8)
    row = {
        "product, each waited for": wall(lambda: A(y), True),
        "product": wall(lambda: A(y), False),
        "add 8 numbers, each waited for": wall(lambda: few.add_(1), True),
        "add 8 numbers": wall(lambda: few.add_(1), False),
    }
    print(json.dumps(row), flush=True)
    print(json.dumps(kernels(lambda: A(y))), flush=True)
    host = y.cpu()
    for frames in map(int, a.frames.split(",")):
        given = host[None].expand(frames, *host.shape).contiguous()
        out = torch.zeros((frames, *image.shape), dtype=torch.complex64)
        solve = functools.partial(mr.series, A, given, out, device=card)
        solve()
        times = []
        for _ in range(5):
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            solve()
            times.append(1e3 * (time.perf_counter() - start) / frames)
        more = (torch.cuda.max_memory_allocated() - before) / 2**20
        spent = collections.Counter()
        undo = stages(spent)
        solve()
        undo()
        row = {"frames": frames, "ms a frame": [round(t, 3) for t in sorted(times)]}
        row |= {"added_MiB": round(more), "bytes in": host.numel() * 8}
        row["stages"] = {k: round(v / frames, 3) for k, v in spent.items()}
        off = float((out[-1] - image.cpu()).norm() / image.norm())
        print(json.dumps(row | {"error": round(off, 4)}), flush=True)
        if frames == 60:
            print(json.dumps(kernels(solve, 1)), flush=True)


if __name__ == "__main__":
    main()
