"""A volume turned by the general passes, beside the kernel written for it by hand.

    python bench_turns.py --device cuda

Every line is a process of its own: milliseconds (least and median), and the MiB that
the first run left taken beside the arrays that are given, working memory and all.
``off``: how far the general passes are from the kernel by hand.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time

import torch
from bench_motion import VOXEL, memory, poses
from mrlang import _rigid

SHAPES = {"slab": (32, 432, 496), "cube": (192, 192, 192), "small": (128, 128, 128)}
CASES = {"there": (0, 0), "back": (0, 0), "back, added": (0, 0)}
CASES |= {"there, basis of 5": (5, 0), "back, basis of 5": (5, 0)}
CASES |= {"there, phase": (0, 1), "back, phase": (0, 1)}


def taken(device):
    if device == "cuda":
        free, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return -(free + cached) / 2**20
    return memory("VmHWM")


def one(case, shape, way, device, repeats):
    grid, (K, phased) = SHAPES[shape], CASES[case]
    g = torch.Generator().manual_seed(1)

    def cplx(*n):
        return torch.randn(*n, dtype=torch.complex64, generator=g).to(device)

    turns, shifts = poses(oblique=True)
    numbers = _rigid.shear_passes(turns, shifts, grid, VOXEL)[1]
    row, phase = (cplx(K) if K else None), (cplx(*grid) if phased else None)
    images = cplx(*([K] if K else []), *grid)
    back = case.startswith("back")
    ends = {("add" if back else "load"): [images]} if case != "back" else {}
    volume = cplx(*grid)
    what = _rigid.ADJOINT if back else _rigid.FORWARD
    run = _rigid._by_passes if way == "passes" else _rigid._turned
    where = "cpu" if way == "passes" else device
    numbers = numbers.contiguous().to(where)

    def go():
        assert run(numbers, grid, what, [volume], **ends, basis=row, phase=phase)
        if device == "cuda":
            torch.cuda.synchronize()

    before = taken(device)
    go()
    more, times = taken(device) - before, []
    for _ in range(repeats):
        start = time.perf_counter()
        go()
        times.append(1e3 * (time.perf_counter() - start))
    found = {"ms": [round(f(times), 2) for f in (min, statistics.median)]}
    found["MiB"] = round(more, 1)
    if way == "passes":
        x, answers = cplx(*grid), []
        for f, n in ((run, numbers), (_rigid._turned, numbers.to(device))):
            work = [x.clone()]
            kept = {k: [v[0].clone()] for k, v in ends.items()}
            f(n, grid, what, work, **kept, basis=row, phase=phase)
            answers.append(kept["add"][0] if "add" in kept else work[0])
        off = (answers[0] - answers[1]).norm() / answers[1].norm()
        found["off"] = f"{float(off):.1e}"
    print(json.dumps(found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--shapes", nargs="+", default=["slab", "cube"])
    parser.add_argument("--one", nargs=3)
    args = parser.parse_args()
    if args.one:
        return one(*args.one, args.device, args.repeats)
    for shape in args.shapes:
        for case in CASES:
            for way in ("hand", "passes"):
                again = [sys.executable, __file__, "--one", case, shape, way]
                again += ["--device", args.device, "--repeats", str(args.repeats)]
                ran = subprocess.run(again, capture_output=True, text=True)
                said = (ran.stdout if ran.returncode == 0 else ran.stderr).strip()
                last = said.splitlines()[-1] if said else ran.returncode
                print(f"{shape} | {case} | {way} | {last}", flush=True)


if __name__ == "__main__":
    main()
