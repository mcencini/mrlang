"""The generated line kernel of a 2-D subspace encoding, by the length of its
lines and by what a block of threads holds.

    MRLANG_LINES=1 python bench/line_lengths.py [cuda]

The normal of 64 coils and rank 4 on square images: nanoseconds a point for
the whole kernel, without its transforms, and up to each pass, then for other
numbers of threads and lines to a block.  One process, a warm run before each.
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


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    coils, rank = 64, 4
    print("| way |" + "".join(f" {n} |" for n in LENGTHS))
    print("| --- |" + " --- |" * len(LENGTHS))
    rows = {str(w): [] for w in WAYS}
    for n in LENGTHS:
        g = torch.Generator().manual_seed(1)
        maps = torch.randn(coils, n, n, dtype=torch.complex64, generator=g).to(device)
        basis = torch.linalg.qr(torch.randn(24, rank, generator=g))[0].T
        mask = (torch.rand(24, n, n, generator=g) < 0.2).float()
        N = mr.Sense(maps, mask=mask.to(device), basis=basis.to(device)).N
        x = torch.ones(rank, n, n, dtype=torch.complex64, device=device)
        for way in WAYS:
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
                rows[str(way)].append(f"{best * 1e9 / (coils * x.numel()):.3f}")
            except RuntimeError as e:
                rows[str(way)].append(f"no: {str(e)[:20]}")
            finally:
                if was:
                    _runtime.tune_lines(**was)
    for way, found in rows.items():
        print(f"| {way} | " + " | ".join(found) + " |")
    print(_runtime.LINE_CALLS)


if __name__ == "__main__":
    main()
