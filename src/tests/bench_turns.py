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
#: Two volumes at once: how one changes with the numbers, and the derivatives by them.
PAIRS = {
    f"{what}{more}": k
    for what in ("change", "gradient")
    for more, k in (
        ("", (0, 0)),
        (", one image", (0, 0)),
        (", phase", (0, 1)),
        (", basis of 5", (5, 0)),
    )
}
CASES |= PAIRS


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
    back, two = case.startswith(("back", "gradient")), case in PAIRS
    ends = {}
    if "," in case or case == "there":
        images = [cplx(*([K] if K else []), *grid)]
        if two:  # the other is zero, or nobody asks for it
            images.insert(0 if back else 1, None)
        ends = {"add" if back else "load": images}
    work = [cplx(*grid) for _ in range(1 + two)]
    what = getattr(_rigid, ("ADJOINT" if back else "FORWARD"))
    if two:
        what = _rigid.GRADIENT if back else _rigid.TANGENT
    by = 1e-3 * torch.randn(5, 3, dtype=torch.float64, generator=g)
    run = _rigid._by_passes if way == "passes" else _rigid._turned

    def at(way):
        """The numbers, and their change or the sums, where each reads them."""
        where = "cpu" if way == "passes" else device
        told = {"by": by.to(device if back else where).clone()} if two else {}
        return numbers.contiguous().to(where), told

    given = at(way)

    def go():
        assert run(
            *(given[0], grid, what, work), **ends, **given[1], basis=row, phase=phase
        )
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
        x, answers = [cplx(*grid) for _ in work], []
        for f, name in ((run, way), (_rigid._turned, "hand")):
            mine, (n, told) = [v.clone() for v in x], at(name)
            kept = {
                k: [v if v is None else v.clone() for v in t] for k, t in ends.items()
            }
            f(n, grid, what, mine, **kept, **told, basis=row, phase=phase)
            seen = [v for v in kept.get("add", mine) if v is not None]
            seen += [told["by"]] if what == _rigid.GRADIENT else []
            answers.append(torch.cat([v.ravel() for v in seen]))
        off = (answers[0] - answers[1]).norm() / answers[1].norm()
        found["off"] = f"{float(off):.1e}"
    print(json.dumps(found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--shapes", nargs="+", default=["slab", "cube"])
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--one", nargs=3)
    args = parser.parse_args()
    if args.one:
        return one(*args.one, args.device, args.repeats)
    for shape in args.shapes:
        for case in args.cases:
            for way in ("hand", "passes"):
                again = [sys.executable, __file__, "--one", case, shape, way]
                again += ["--device", args.device, "--repeats", str(args.repeats)]
                ran = subprocess.run(again, capture_output=True, text=True)
                said = (ran.stdout if ran.returncode == 0 else ran.stderr).strip()
                last = said.splitlines()[-1] if said else ran.returncode
                print(f"{shape} | {case} | {way} | {last}", flush=True)


if __name__ == "__main__":
    main()
