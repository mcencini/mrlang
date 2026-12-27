"""Whole solves at odd lengths, on the grid: time, peak memory beside the data, and how
far each image is from the known one and from the image without a budget.

    python bench/odd_solves.py [--budgets none,512MiB] [--small]     # one process
"""

import argparse
import contextlib
import json
import os
import pathlib
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src" / "tests")]

import torch  # noqa: E402
from card_memory import host_peak, peak  # noqa: E402
from cases import KINDS, Case  # noqa: E402
from round import Own  # noqa: E402

import mrlang as mr  # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--budgets", default="none,512MiB")
p.add_argument("--small", action="store_true")
p.add_argument("--device", default="cuda")
p.add_argument(
    "--way",
    choices=["default", "plain", "callbacks"],
    default="default",
    help="Choose the odd transform way for this process",
)
p.add_argument("--only", type=int, choices=[45, 135, 255])
p.add_argument(
    "--solve", choices=["cg-lines", "fista-wavelet-lines", "admm-tv-lines", "gradient"]
)
a = p.parse_args()
cuda = a.device == "cuda"
if a.way == "default":
    os.environ.pop("MRLANG_LINES", None)
else:
    os.environ["MRLANG_LINES"] = "0" if a.way == "plain" else a.way


def gradient(c, maps, x, mask):
    """Of a CG solve, for the coil maps: a solve forwards and one backwards."""
    leaf = maps.clone().requires_grad_()
    b = mr.Sense(maps, mask=mask).N(x)

    def go():
        N = mr.Sense(leaf, mask=mask).N + 1e-2 * mr.Identity(x.shape)
        image = mr.cg(N, b, iters=c.iters, tol=0.0)
        return torch.autograd.grad(image.abs().square().sum(), leaf)[0]

    return go


points = KINDS["normal-points"][0]
for n in (a.only,) if a.only else ((45,) if a.small else (135, 255)):
    for kind in ("cg-lines", "fista-wavelet-lines", "admm-tv-lines", "gradient"):
        if a.solve and a.solve != kind:
            continue
        c = Case(kind, (n, n, n), 8, iters=5)
        data = points(c, a.device)
        first = None
        for budget in a.budgets.split(","):
            with contextlib.nullcontext() if budget == "none" else mr.memory(budget):
                if kind == "gradient":
                    go, off = gradient(c, *data), None
                else:
                    run = KINDS[kind][1](c, *data)
                    go, off = run.apply, run.error
                if cuda:
                    torch.cuda.empty_cache()
                own = Own() if cuda else None
                baseline = torch.cuda.memory_allocated() / 2**20 if cuda else None
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                try:
                    out = go()
                    if cuda:
                        torch.cuda.synchronize()
                        cold = torch.cuda.max_memory_allocated() / 2**20 - baseline
                        most, driver = peak(go)
                    else:
                        cold, driver = None, None
                        most = host_peak(go)
                finally:
                    whole = round(own.stop()) if cuda else None  # not while timed
                times = []
                for _ in range(5):
                    begun = time.perf_counter()
                    go()
                    if cuda:
                        torch.cuda.synchronize()
                    times.append(1e3 * (time.perf_counter() - begun))
            first = out if first is None else first
            row = {
                "n": n,
                "solve": kind,
                "budget": budget,
                "way": a.way,
                "device": a.device,
            }
            row |= {"ms": round(statistics.median(times), 2)}
            row |= {"best": round(min(times), 2)}
            row |= {"peak_mib": round(most, 1), "process_mib": whole}
            if cuda:
                row |= {
                    "baseline_mib": round(baseline, 1),
                    "cold_allocated_mib": round(cold, 1),
                    "driver_peak_mib": round(driver, 1),
                }
            row |= {"error": off and off(out)}
            row |= {"from_unbudgeted": float((out - first).norm() / first.norm())}
            row |= {"norm": float(out.norm())}
            print(json.dumps(row), flush=True)
            del out, go
