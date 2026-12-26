"""What a solve costs around its iterations: conjugate gradients on a Cartesian volume
with a pattern alike along the readout, one solve after another.

    python bench/short_solves.py [cuda|cpu] [n=256] [coils=8] [iters=1,5,30] [solves=20]

Prints the least and the median time of a solve once two have run, and on a card the
memory PyTorch holds between solves beyond the data and at most in a solve.
"""

import statistics
import sys
import time

import mrlang as mr
import torch

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cpu")
n, coils = int(given.get("n", 256)), int(given.get("coils", 8))
cuda = device == "cuda"

make = torch.Generator(device).manual_seed(0)
how = dict(dtype=torch.complex64, device=device, generator=make)
maps = torch.randn(coils, n, n, n, **how) / coils**0.5
mask = (torch.rand(n, n, 1, device=device, generator=make) < 0.3).float()
b = torch.randn(n, n, n, **how)
before = torch.cuda.memory_allocated() if cuda else 0
A = mr.Sense(maps, mask=mask)
for iters in map(int, given.get("iters", "1,5,30").split(",")):
    took = []
    for _ in range(int(given.get("solves", 20)) + 2):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        x = mr.cg(A.N, b, iters=iters)
        if cuda:
            torch.cuda.synchronize()
        took.append(1e3 * (time.perf_counter() - start))
        size, said = float(x.norm()), ""
        del x
    if cuda:
        held = torch.cuda.memory_allocated() - before
        peak = torch.cuda.max_memory_allocated() - before
        said = f"  held {held / 2**20:.1f} MiB  peak {peak / 2**20:.1f} MiB"
    least, middle = min(took[2:]), statistics.median(took[2:])
    print(
        f"{device} {n}^3 {coils} coils, {iters:2d} steps: {least:.2f} ms, "
        f"median {middle:.2f}, first {took[0]:.1f}{said}  norm {size:.7g}",
        flush=True,
    )
