"""Times of the wavelet steps of any size against the generated kernels.

    python src/tests/bench_wavelet.py cpu|cuda
"""

# ruff: noqa: B023, E402, E501, F821, UP038

import statistics
import sys
import time

import mrlang as mr
import torch
from card_memory import peaks
from mrlang._wavelet import AnyWavelet

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
CUDA = DEVICE == "cuda"


def timed(f):
    f()
    times = []
    for _ in range(15):
        if CUDA:
            torch.cuda.synchronize()
        start = time.perf_counter()
        f()
        if CUDA:
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times)


print(DEVICE, "" if CUDA else (mr.cpu_level(), torch.get_num_threads()))
print("ms: forward, and there and back; steps of any size | generated kernels")
for shape, axes in (
    ((8, 256, 256), (1, 2)),
    ((1024, 1024), (0, 1)),
    ((128, 128, 128), (0, 1, 2)),
):
    x = torch.randn(shape, dtype=torch.complex64, device=DEVICE)
    for family, name in (("dau2", "db2"), ("db4", "db4")):
        W = AnyWavelet(shape, axes, 3, family)
        P = mr.Wavelet(shape, axes, 3, name)
        new = timed(lambda: W(x)), timed(lambda: W.inverse(W(x)))
        old = timed(lambda: P(x)), timed(lambda: P.H(P(x)))
        print(
            shape,
            family,
            *(f"{t:7.2f}" for t in new),
            " |",
            *(f"{t:7.2f}" for t in old),
            peaks(lambda: W(x), DEVICE),
            " |",
            peaks(lambda: P(x), DEVICE),
        )
