"""What it takes to make the function A^H A convolves with: seconds and peak memory.

    MRLANG_WISDOM=0 python bench/toeplitz_function.py [n=128] [rank=4] [device=cpu]
        [ways=True,sets,lines,pairs] [samples=5e6]

500 frames, denser towards the centre; ``samples`` is their number at 256^3, and
rank 0 is no basis.  On a card everything is counted, cuFFT's own memory as well.
Run a way in a process of its own for its peak.
"""

import ctypes
import gc
import os
import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tests"))
from card_memory import host_peak, peak  # noqa: E402


def main():
    given = dict(a.split("=", 1) for a in sys.argv[1:])
    n, rank = int(given.get("n", 128)), int(given.get("rank", 4))
    device = given.get("device", "cpu")
    frames = 500
    count = int(float(given.get("samples", 5e6)) * (n / 256) ** 3 / frames)
    torch.manual_seed(0)
    traj = (torch.randn(frames, count, 3) * n / 6).clamp(-n / 2, n / 2).to(device)
    weights = torch.rand(frames, count).to(device)
    basis = torch.linalg.qr(torch.randn(frames, rank))[0].T.contiguous().to(device)
    shape = ((rank,) if rank else ()) + (n,) * 3

    def make(how):
        A = mr.NUFFT(
            traj, shape, weights=weights, basis=basis if rank else None, toeplitz=how
        )
        return A._toeplitz_made()

    print("| way | schedule | s | peak MiB |\n| --- | --- | --- | --- |")
    for way in given.get("ways", "True").split(","):
        how = {"True": True}.get(way, way)
        best = float("inf")  # the first one loads the kernels
        for _ in range(3):
            start = time.perf_counter()
            made = make(how)
            if device != "cpu":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
            taken = type(made).__name__
            del made
            gc.collect()
        _runtime.release_scratch()
        if device == "cpu":
            ctypes.CDLL(None).malloc_trim(0)
            most = host_peak(lambda how=how: make(how))
        else:
            most = peak(lambda how=how: make(how))[1]
        print(f"| {way} | {taken} | {best:.2f} | {most:.0f} |", flush=True)


if __name__ == "__main__":
    main()
