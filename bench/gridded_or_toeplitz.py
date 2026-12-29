"""The normal operator of samples off the grid, gridded or as a convolution: what it
takes to make, one application, and what each adds to the memory at its highest.

    MRLANG_WISDOM=0 python bench/gridded_or_toeplitz.py way=gridded|toeplitz
        [n=256] [rank=4] [coils=6] [samples=0.3] [device=cuda] [card=8G]

``samples`` a voxel, in 500 frames and denser towards the centre; rank 0 is no basis.
``card``: memory that is really free, the rest is taken by an array.  One way a
process, a line of JSON each.
"""

import json
import os
import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tests"))
from card_memory import host_peak, peak  # noqa: E402


def main():
    given = dict(a.split("=", 1) for a in sys.argv[1:])
    n, rank, coils = (
        int(given.get(k, v)) for k, v in (("n", 256), ("rank", 4), ("coils", 6))
    )
    device, way = given.get("device", "cuda"), given["way"]
    frames, each = 500, float(given.get("samples", 0.3))
    count = int(each * n**3 / frames)
    torch.manual_seed(0)
    traj = (torch.randn(frames, count, 3) * n / 6).clamp(-n / 2, n / 2).to(device)
    maps = torch.randn(coils, n, n, n, dtype=torch.complex64).to(device)
    basis = torch.linalg.qr(torch.randn(frames, rank))[0].T.contiguous().to(device)
    A = mr.Sense(
        maps,
        traj=traj,
        weights=torch.rand(frames, count).to(device),
        basis=basis if rank else None,
        toeplitz=way == "toeplitz",
    )
    x = torch.randn(A.ishape, dtype=torch.complex64).to(device)
    if "card" in given:
        size = float(given["card"].rstrip("G")) * 2**30
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        held = torch.empty(int(free - size), dtype=torch.uint8, device=device)

    def wait():
        if device != "cpu":
            torch.cuda.synchronize()

    def most(f):
        if device == "cpu":
            _runtime.release_scratch()
            return host_peak(f)
        return peak(f)[1]

    kept = []

    def first():
        start = time.perf_counter()
        kept.append(A.N)
        y = kept[0](x)
        wait()
        kept.append(time.perf_counter() - start)
        return y

    out = {k: given.get(k) for k in ("way", "card")}
    out.update(n=n, rank=rank, coils=coils, samples=each)
    out["first_MiB"] = round(most(first))
    N, out["first_s"] = kept[0], round(kept[1], 3)
    times = []
    while len(times) < 5 or (sum(times) < 2 and len(times) < 30):
        start = time.perf_counter()
        N(x)
        wait()
        times.append(time.perf_counter() - start)
    out["ms"] = round(1e3 * statistics.median(times), 1)
    out["MiB"] = round(most(lambda: N(x)))
    schedule = getattr(A._factors()[0], "_schedule", None)
    out["schedule"] = getattr(schedule, "label", None)
    if "card" in given:
        del held
    print(json.dumps(out), flush=True)


main()
