"""Multiband EPI on the processor, from samples on the gradient's ramps to a real
image: ramp resampling, slices apart, lines unfolded, coils combined, homodyne.

    python bench/multiband.py                  # every case, a process each
    python bench/multiband.py --case mb1mm --step chain

The time is the best of 60, and the peak what a call takes beside its input, after
the first one, with memory that was given back returned to the system first.  Set
MRLANG_SHORT=0 for whole transforms and all lines resampled.
"""

import argparse
import ctypes
import json
import pathlib
import subprocess
import sys
import time

sys.path[:0] = [
    str(pathlib.Path(__file__).parents[1] / p) for p in ("bench", "src/tests", "tools")
]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, MULTIBAND, lattice, rss, rss_reset, scene  # noqa: E402
from mrlang import tools  # noqa: E402
from series import slices_apart  # noqa: E402

STEPS = "ramps", "unfold", "homodyne", "operator", "chain", "normal"


def step(case, which):
    """What is timed, and its input."""
    shape, ry, rz, pf = CASES[case]
    count, ny, nx = shape
    maps, image = scene(shape, 12)
    m = lattice(shape, ry, rz, pf)
    calibrated, y = slices_apart(maps, image, m)
    A = calibrated()
    grid = (torch.arange(nx) - nx // 2) / nx
    taken = torch.sin(torch.linspace(-1.2, 1.2, 2 * nx)) / 1.8641
    on_ramps = mr.RampResampling(grid, taken, nx, y.shape, regularization=0)(y)
    R = mr.RampResampling(taken, grid, nx, on_ramps.shape)
    lines = m.any(0)
    on = torch.zeros(ny, nx)
    on[int(lines.nonzero()[0]) :] = 1
    if which == "ramps":
        return R, on_ramps
    if which == "unfold":
        return A, y
    if which == "homodyne":
        return lambda x: tools.homodyne(x, on), A(y)
    W = A @ R
    if which == "operator":
        return W, on_ramps
    if which == "chain":
        return lambda s: tools.homodyne(W(s), on), on_ramps
    # Multiband SENSE: the phases of the slices from the lines each was read on.
    part = m.int().argmax(0)
    turns = (torch.arange(count) - count // 2)[:, None] * (part - count // 2) / count
    row = torch.polar(lines.float().expand(count, ny), -2 * torch.pi * turns)
    C = mr.Coils(maps, shape)
    row = row[None, :, :, None].expand(1, count, ny, nx)
    M = mr.Mix(row, C.oshape, axis=1)
    return (M @ mr.FFT(C.oshape, axes=(2, 3)) @ C).N, image


def run(case, which):
    f, x = step(case, which)
    f(x)
    ctypes.CDLL(None).malloc_trim(0)
    rss_reset()
    before, best = rss("VmRSS"), float("inf")
    for _ in range(60):
        t = time.perf_counter()
        f(x)
        best = min(best, time.perf_counter() - t)
    peak = rss("VmHWM") - before
    return {"case": case, "step": which, "ms": round(1e3 * best, 2), "MiB": round(peak)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=MULTIBAND)
    parser.add_argument("--step", choices=STEPS, default="chain")
    a = parser.parse_args()
    if a.case:
        print(json.dumps(run(a.case, a.step)))
        return
    for case in MULTIBAND:
        for which in STEPS:
            command = [sys.executable, __file__, "--case", case, "--step", which]
            done = subprocess.run(command, capture_output=True, text=True)
            print(done.stdout.strip() or done.stderr[-300:], flush=True)


if __name__ == "__main__":
    main()
