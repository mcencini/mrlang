"""The passes between unknown maps and images: by the compiler and by hand, in turn.

    python bench_between.py [cpu|cuda] [volume side]

Three maps, but for echoes of water, fat, R2* and the field, which have eight.
Each line: milliseconds by hand and by the compiler, the medians.
"""

import statistics
import sys
import time
from functools import partial

import torch
from mrlang._between import KINDS, Between
from test_between import by_hand, cplx, made


def timed(run, device: str) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    run()
    if device == "cuda":
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start)


def compare(grid, coils: int, images: int, device: str) -> None:
    S = cplx(coils, *grid, device=device)
    u = cplx(coils, images, *grid, device=device)
    print(f"{grid}, {coils} coils, {images} images")
    for kind in KINDS:
        maps = 8 if kind == "echoes" else 3
        x = cplx(maps + coils, *grid, device=device)
        s, w = made(kind, maps, images, grid, device)
        ours = Between(s, w, S)
        for gather in (False, True):
            hand, own = [], []
            what = 0, gather, x, u, 0.7 if gather else 1.0
            ways = partial(by_hand, s, w, S, *what), partial(ours, *what)
            for _ in range(22):
                hand.append(timed(ways[0], device))
                own.append(timed(ways[1], device))
                x.mul_(0.5)  # what is gathered adds up
            if not ways[1]():
                print("no such kernels in the models' library")
                return
            by, us = (statistics.median(v[2:]) for v in (hand, own))
            way = "gather" if gather else "images"
            print(f"  {kind:10}{way}  {by:8.3f}  {us:8.3f}  {us / by:5.2f}")


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    side = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    for images in (1, 4):
        compare((side,) * 3, 1, images, device)
    for images in (1, 4, 16):
        compare((256, 256), 8, images, device)
