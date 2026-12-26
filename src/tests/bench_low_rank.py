"""Times of the compiled low-rank shrinkage.

    python src/tests/bench_low_rank.py cpu|cuda [directory of other builds of the module]

With a directory, that build runs in turn with the installed one. The last
columns are each result's distance from that of ``torch.linalg.eigh``.
"""

# ruff: noqa: B023, E402, E501, F821, UP038

import ctypes
import pathlib
import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _priors, _runtime

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
CUDA = DEVICE == "cuda"
new = _runtime.low_rank_library(DEVICE)
libs = {"now": new}
if len(sys.argv) > 2:
    other = ctypes.CDLL(str(pathlib.Path(sys.argv[2]) / pathlib.Path(new._name).name))
    name = f"mrlang_{DEVICE}_low_rank"
    f, g = getattr(other, name), getattr(new, name)
    f.argtypes, f.restype = g.argtypes, g.restype
    libs["other"] = other

libs["eigh"] = None  # torch.linalg.eigh on groups of blocks
_priors._COMPILED_UP_TO = {"cpu": 48, "cuda": 48}
print(DEVICE, "" if CUDA else (mr.cpu_level(), torch.get_num_threads()))
print(f"{'shape':>20} {'block':>5} {'matrix':>9}", *(f"{k:>8} ms" for k in libs))
for shape, block, axes in (
    ((5, 256, 256), 8, (-2, -1)),
    ((8, 256, 256), 8, (-2, -1)),
    ((20, 256, 256), 8, (-2, -1)),
    ((48, 128, 128), 8, (-2, -1)),
    ((200, 128, 128), 4, (-2, -1)),
    ((5, 64, 64, 64), 8, (-3, -2, -1)),
    ((5, 128, 128, 128), 4, (-3, -2, -1)),
):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    x = (x + 3 * x[:1]).to(DEVICE)
    k = sorted((shape[0], block ** len(axes)))
    t = 0.7 * k[1] ** 0.5
    work, times, results = x.clone(), {k: [] for k in libs}, {}
    for turn in range(9):
        for name, lib in libs.items():
            _priors.low_rank_library = lambda kind, lib=lib: lib
            shifts = (3,) * len(axes)
            work.copy_(x)
            if CUDA:
                torch.cuda.synchronize()
            start = time.perf_counter()
            if lib is None:
                rolled = work.roll([-s for s in shifts], axes)
                work = _priors.low_rank_threshold(rolled, t, block, axes).roll(
                    shifts, axes
                )
            else:
                assert _priors._shrink_in_place(work, t, block, axes, None, shifts)
            if CUDA:
                torch.cuda.synchronize()
            if turn:
                times[name].append(1e3 * (time.perf_counter() - start))
            else:
                results[name] = work.clone()
    row = [f"{statistics.median(v):11.2f}" for v in times.values()]
    b = results["eigh"]
    row += [f"{float((a - b).norm() / b.norm()):9.1e}" for a in results.values()]
    print(f"{str(shape):>20} {block:>5} {k[0]:>4}x{k[1]:<4}", *row)
