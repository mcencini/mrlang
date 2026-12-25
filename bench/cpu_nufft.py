"""The CPU's NUFFT with coil maps: time and peak memory by the number of threads.

    MRLANG_WISDOM=0 python bench/cpu_nufft.py [n=160] [rank=4] [coils=4] [threads=4,16]

Samples in 500 frames, denser towards the centre, five million at 256^3; rank 0 is
no basis.  Peaks are taken with nothing kept from earlier calls, times are the best of 3.
"""

import ctypes
import os
import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tests"))
from card_memory import host_peak  # noqa: E402


def encoding(n, rank, coils):
    torch.manual_seed(0)
    frames = 500
    count = int(5e6 * (n / 256) ** 3 / frames)
    traj = (torch.randn(frames, count, 3) * n / 6).clamp(-n / 2, n / 2)
    maps = torch.randn(coils, n, n, n, dtype=torch.complex64)
    basis = torch.linalg.qr(torch.randn(frames, rank))[0].T.contiguous()
    weights = torch.rand(frames, count)
    basis = basis if rank else None
    return mr.Sense(maps, traj=traj, weights=weights, basis=basis, toeplitz=False)


def main():
    given = dict(a.split("=", 1) for a in sys.argv[1:])
    n, rank, coils = (
        int(given.get(k, v)) for k, v in (("n", 160), ("rank", 4), ("coils", 4))
    )
    print("| threads | operator | s | peak MiB |\n| --- | --- | --- | --- |")
    for threads in map(int, given.get("threads", "4").split(",")):
        torch.set_num_threads(threads)
        A = encoding(n, rank, coils)
        x = torch.randn(A.ishape, dtype=torch.complex64)
        y = A(x)
        runs = {
            "forward": lambda A=A, x=x: A(x),
            "adjoint": lambda A=A, y=y: A.H(y),
            "normal": lambda A=A, x=x: A.N(x),
        }
        for name, f in runs.items():
            f()
            best = float("inf")
            for _ in range(3):
                start = time.perf_counter()
                f()
                best = min(best, time.perf_counter() - start)
            _runtime.release_scratch()
            if sys.platform.startswith("linux"):
                ctypes.CDLL(None).malloc_trim(0)
            peak = host_peak(f)
            print(f"| {threads} | {name} | {best:.3f} | {peak:.0f} |", flush=True)


main()
