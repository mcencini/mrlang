"""A whole fMRI series from a file to a file (``mr.series``): time a frame, peak
memory, and the calibration by itself.

    python bench/series.py --case hcp --way sense --frames 300 --folder /scratch
    python bench/series.py --all

Matrices, accelerations and coils are those of src/tests/bench_epi.py.  ``whole``
reads all frames first, as a script without ``mr.series`` does.  The files are taken
out of the system's cache before the run, so reading is from the disk.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "tests"), str(ROOT / "tools")]
import mrlang as mr  # noqa: E402
from bench_epi import CASES, lattice, rss, rss_reset, scene  # noqa: E402

RUNS = [
    *[
        (c, w, n)
        for c in ("hcp", "mb1mm")
        for w in ("sense", "slice")
        for n in (20, 300)
    ],
    *[("lam3d", w, n) for w in ("sense", "grappa") for n in (4, 12)],
]


def slices_apart(maps, image, m):
    """Slice GRAPPA, GRAPPA in plane, the transform and the coils as one operator,
    and the samples of one frame (``multiband`` of bench_epi.py)."""
    count, ny, nx = maps.shape[1:]
    F = mr.FFT((maps.shape[0], ny, nx), axes=(1, 2))
    single = torch.stack([F(maps[:, b] * image[b]) for b in range(count)])
    lines = m.any(0).nonzero().flatten()
    ry = int(lines[1] - lines[0])
    part = m[:, lines].int().argmax(0)
    bands, along = torch.arange(count) - count // 2, torch.arange(ny) - int(lines[0])
    step = int(part[1] - part[0]) / ry
    turns = bands[:, None] * (int(part[0]) - count // 2 + step * along) / count
    phase = torch.exp(-2j * torch.pi * turns)
    on = m.any(0)[:, None].expand(ny, nx)
    y = (single * phase[:, None, :, None]).sum(0) * on
    acs = single[:, :, ny // 2 - 16 : ny // 2 + 16, nx // 2 - 16 : nx // 2 + 16]

    def calibrated():
        S = mr.SliceGrappa(single, phase, on, (9, 9))
        G = mr.Grappa(acs, on, (9, 9))
        C = mr.Coils(maps, image.shape)
        return C.H @ mr.FFT(G.oshape, axes=(2, 3)).H @ G @ S

    return calibrated, y


def made(case, way):
    """What calibrates, the samples of a frame, and the image behind them."""
    shape, ry, rz, pf = CASES[case]
    maps, image = scene(shape, 12)
    m = lattice(shape, ry, rz, pf)
    if way == "slice":
        return *slices_apart(maps, image, m), image
    A = mr.Sense(maps, mask=m[:, :, None].float())
    y = A(image)
    if way == "sense":
        return lambda: A, y, image
    full = mr.FFT(maps.shape, axes=(1, 2, 3))(maps * image)
    near = [slice(n // 2 - min(n, 32) // 2, n // 2 + min(n, 32) // 2) for n in shape]
    near[0] = near[0] if shape[0] > 32 else slice(None)
    acs = full[(slice(None), *near)].clone()
    mask = m[:, :, None].expand(shape)

    def calibrated():
        G = mr.Grappa(acs, mask, (rz + 1 + rz % 2, 9, 9))
        return mr.Coils(maps, shape).H @ mr.FFT(maps.shape, axes=(1, 2, 3)).H @ G

    return calibrated, y, image


def lines_alone(calibrated, y):
    """The same from the acquired lines alone, in the order of the grid."""
    axes = y.dim() - 2  # of the grid that lines are taken along
    at = (y != 0).any(0).any(-1).nonzero()
    S = mr.Sampled(at, y.shape, ndim=axes + 1)
    return lambda: calibrated() @ S.H, y[(slice(None), *at.T)].clone()


def run(case, way, frames, folder, whole, lines=False):
    calibrated, y, image = made(case, way)
    if lines:
        calibrated, y = lines_alone(calibrated, y)
    data, out = (pathlib.Path(folder) / f"series-{n}.npy" for n in ("y", "x"))
    kept = np.lib.format.open_memmap(data, "w+", "c8", (frames, *y.shape))
    for i in range(frames):
        kept[i] = (y * (1 + 0.1 * (i % 7))).numpy()
    kept.flush()
    del kept
    t = time.perf_counter()
    A = calibrated()
    calibration = time.perf_counter() - t

    if way == "sense":
        prepare = A.H

        def solve(b):
            return mr.cg(A.N, b, lam=1e-3, iters=10)

    else:
        prepare, solve = None, A
    some = y[None] if prepare is None else prepare(y)[None]
    solve(some)  # kernels loaded, plans made
    del some
    with open(data, "rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    rss_reset()
    before = rss("VmRSS")
    t = time.perf_counter()
    given = np.load(data, mmap_mode=None if whole else "r")
    if whole:
        b = torch.from_numpy(given)
        np.save(out, solve(b if prepare is None else prepare(b)).numpy())
    else:
        mr.series(solve, given, out, prepare=prepare)
    took = time.perf_counter() - t
    peak = rss("VmHWM") - before
    x = np.load(out, mmap_mode="r")
    last = torch.from_numpy(np.array(x[-1])) / (1 + 0.1 * ((frames - 1) % 7))
    return {
        "case": case,
        "way": way,
        "lines_alone": lines,
        "frames": frames,
        "whole": whole,
        "ms_a_frame": round(1e3 * took / frames, 1),
        "peak_MiB": round(peak),
        "data_MiB_a_frame": round(y.numel() * 8 / 2**20, 1),
        "calibration_ms": None if way == "sense" else round(1e3 * calibration),
        "error": round(float((last - image).norm() / image.norm()), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="hcp")
    parser.add_argument("--way", choices=("sense", "grappa", "slice"), default="sense")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--folder", default="/tmp")
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--lines", action="store_true", help="the acquired ones alone")
    parser.add_argument("--all", action="store_true")
    a = parser.parse_args()
    if not a.all:
        print(json.dumps(run(a.case, a.way, a.frames, a.folder, a.whole, a.lines)))
        return
    for case, way, frames in RUNS:
        for whole in ([], ["--whole"]):
            command = [sys.executable, __file__, "--case", case, "--way", way]
            command += ["--frames", str(frames), "--folder", a.folder, *whole]
            done = subprocess.run(command, capture_output=True, text=True)
            print(done.stdout.strip() or done.stderr[-300:], flush=True)


if __name__ == "__main__":
    main()
