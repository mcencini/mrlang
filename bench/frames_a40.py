"""A and A.H of a series with a mask for each frame, coils stored first (pull request
228).

    python bench/frames_a40.py cuda

Run it on both sides, with PYTHONPATH on each.  Time of one product, the least of ten,
the peak of memory beside input, maps and mask (the output counts), the steps of the plan
and a sum of the output to compare.
"""

import sys
import time

import mrlang as mr
import torch
from mrlang import _algebra, _apply

SMALL, VOLUMES = (40, (192, 192)), (6, (192, 192, 192))
#: together: one mask of all frames.  blocks: one encoding a frame, made one after the
#: other and stored coils first.  real: the same of images with a known phase.
CASES = (
    ("together", *SMALL),
    ("blocks", *SMALL),
    ("real", *SMALL),
    ("together", *VOLUMES),
    ("blocks", *VOLUMES),
    ("real", *VOLUMES),
    ("blocks", 200, (64, 64)),
)


def encoding(kind, maps, mask, g):
    grid = tuple(maps.shape[1:])
    if kind == "together":
        return mr.Sense(maps, mask=mask, basis=(None,))
    each = [(1.0, mr.Sense(maps, mask=m.expand(*grid))) for m in mask]
    B = _algebra._Block(each, 0, 0, True, True)
    A = mr.Permute(B.oshape, (1, 0, *range(2, len(grid) + 2))) @ B
    if kind == "blocks":
        return A
    phase = 6 * torch.rand(*grid, generator=g)
    turn = torch.polar(torch.ones(*grid), phase).to(maps.device)
    return A @ mr.RealPart(A.ishape, len(mask), turn)


def main():
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    card, coils = device.type == "cuda", 8
    for kind, frames, grid in CASES:
        if not card and len(grid) == 3:
            grid = (48, 48, 48)
        g = torch.Generator().manual_seed(0)
        maps = torch.randn(coils, *grid, dtype=torch.complex64, generator=g)
        mask = (torch.rand(frames, *grid[:-1], 1, generator=g) < 0.4).float()
        A = encoding(kind, maps.to(device), mask.to(device), g)
        for word, B in (("A", A), ("A.H", A.H)):
            x = torch.randn(B.ishape, dtype=torch.complex64, generator=g).to(device)
            y = None  # the output of the case before
            B(x)
            if card:
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            least = float("inf")
            for _ in range(10):
                y = None
                start = time.perf_counter()
                y = B(x)
                if card:
                    torch.cuda.synchronize()
                least = min(least, time.perf_counter() - start)
            more = (torch.cuda.max_memory_allocated() - before) / 2**20 if card else 0
            out = y.numel() * 8 / 2**20
            weight = torch.linspace(0, 1, y.numel(), device=device).reshape(y.shape)
            total = complex((y * weight).sum(dtype=torch.complex128))
            steps = len(_apply._plan(B, device).steps)
            print(
                f"{kind:8} {frames:4} x {str(grid):16} {word:4} {1e3 * least:8.2f} ms "
                f"{more:7.0f} MiB (output {out:.0f})  {steps} steps  {total:.6e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
