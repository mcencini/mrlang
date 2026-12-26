"""The generated line kernel of a 2-D subspace encoding, by the length of its
lines and by what a block of threads holds.

    MRLANG_LINES=1 python bench/line_lengths.py [cuda] [volumes]

The normal of 64 coils and rank 4 on square images: nanoseconds a point for
the whole kernel, without its transforms, and up to each pass, then for other
numbers of threads and lines to a block.  One process, a warm run before each.
``volumes``: milliseconds of 3-D normals (8 coils, rank 3) by the threads to a
block.
"""

import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime

LENGTHS = (256, 288, 320, 336, 352, 384, 400, 448, 512, 640)
WAYS = [{}, {"bare": 1}, *({"upto": k} for k in (1, 2, 3, 4))]
WAYS += [{"threads": t} for t in (64, 128, 256, 320, 512)]
WAYS += [{"strided": t, "inner": t} for t in (4, 8, 16)]
WAYS += [{"threads": 128, "strided": 8, "inner": 8}, {"strided": 8}, {"inner": 8}]


VOLUMES = ((192, 192, 192), (256, 256, 256), (32, 432, 496), (40, 270, 310))
VOLUMES += ((90, 128, 128), (320, 240, 240), (128, 128, 128), (160, 224, 224))
THREADS = [{}, *({"threads": t} for t in (128, 192, 256, 320, 384, 512))]


def timed(N, x, way):
    was = _runtime.tune_lines(**way) if way else {}
    try:
        N(x)
        best = float("inf")
        for _ in range(8):
            torch.cuda.synchronize()
            start = time.perf_counter()
            N(x)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return best
    finally:
        if was:
            _runtime.tune_lines(**was)


def normal(coils, rank, n, device):
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g).to(device)
    basis = torch.linalg.qr(torch.randn(24, rank, generator=g))[0].T
    # A volume's samples lie on lines along its first axis.
    lines = n if len(n) == 2 else (1, *n[1:])
    mask = (torch.rand(24, *lines, generator=g) < 0.2).float().expand(24, *n)
    N = mr.Sense(maps, mask=mask.to(device), basis=basis.to(device)).N
    return N, torch.ones(rank, *n, dtype=torch.complex64, device=device)


def volumes(device):
    print("| way |" + "".join(f" {n} |" for n in VOLUMES))
    print("| --- |" + " --- |" * len(VOLUMES))
    rows = {str(w): [] for w in THREADS}
    for n in VOLUMES:
        N, x = normal(8, 3, n, device)
        for way in THREADS:
            try:
                rows[str(way)].append(f"{1e3 * timed(N, x, way):.2f}")
            except RuntimeError as e:
                rows[str(way)].append(f"no: {str(e)[:20]}")
        del N, x
        torch.cuda.empty_cache()
    for way, found in rows.items():
        print(f"| {way} | " + " | ".join(found) + " |")
    print(_runtime.LINE_CALLS)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    if "volumes" in sys.argv[2:]:
        volumes(device)
        return
    coils, rank = 64, 4
    print("| way |" + "".join(f" {n} |" for n in LENGTHS))
    print("| --- |" + " --- |" * len(LENGTHS))
    rows = {str(w): [] for w in WAYS}
    for n in LENGTHS:
        N, x = normal(coils, rank, (n, n), device)
        for way in WAYS:
            try:
                took = timed(N, x, way) * 1e9 / (coils * x.numel())
                rows[str(way)].append(f"{took:.3f}")
            except RuntimeError as e:
                rows[str(way)].append(f"no: {str(e)[:20]}")
    for way, found in rows.items():
        print(f"| {way} | " + " | ".join(found) + " |")
    print(_runtime.LINE_CALLS)


if __name__ == "__main__":
    main()
