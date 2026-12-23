"""The transform alone on a card: cuFFT (through torch) against the line
kernels' own transform, a volume at a time, with the card's peak beside the
time.  Run once plain and once with MRLANG_LINES=1 (the operator then runs
the generated kernel).

    python tests/bench_fft.py --only 192 --batch 4
"""

import argparse
import json
import statistics
import time

import mrlang as mr
import torch
from mrlang import _runtime

parser = argparse.ArgumentParser()
parser.add_argument("--only", type=int, default=192)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--repeats", type=int, default=20)
parser.add_argument("--cpu", action="store_true", help="a dry run of this script")
args = parser.parse_args()
dev = "cpu" if args.cpu else "cuda"


def card() -> float:
    if dev == "cpu":
        return 0.0
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def timed(run) -> dict:
    run()
    held = card()
    times, peak = [], held
    for _ in range(args.repeats):
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        run()
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t))
        peak = max(peak, card())
    return {
        "ms": round(statistics.median(times), 2),
        "min": round(min(times), 2),
        "max": round(max(times), 2),
        "card_MiB": round(peak),
    }


n = args.only
shape = (args.batch, n, n, n)
x = torch.randn(shape, dtype=torch.complex64, device=dev)
out = {"n": n, "batch": args.batch, "before_MiB": round(card())}
out["cufft"] = timed(lambda: torch.fft.fftn(x, dim=(-3, -2, -1), norm="ortho"))
F = mr.FFT(shape, (-3, -2, -1), centred=False)
was = dict(_runtime.LINE_CALLS)
out["operator"] = timed(lambda: F(x))
out["operator_ran"] = {k: _runtime.LINE_CALLS[k] - was[k] for k in was}
want = torch.fft.fftn(x, dim=(-3, -2, -1), norm="ortho")
out["error"] = float((F(x) - want).norm() / want.norm())
print(json.dumps(out))
