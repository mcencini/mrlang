# ruff: noqa: B023, E402, E501, F821, UP038
"""Milliseconds and peak MiB of a sampled pulse with its gradient, forward and
backward by RF and gradient: python bench_pulse.py [cpu|cuda]"""

import sys
import time

import mrlang as mr
import torch

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
SAMPLES = 1000
g = torch.Generator().manual_seed(0)


def timed(f, repeats=20):
    best = float("inf")
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return 1e3 * best


for points in (601, 65536):
    for dtype in (torch.complex64, torch.complex128):
        real = dtype.to_real()
        b1 = (1e-5 * torch.randn(SAMPLES, dtype=dtype, generator=g)).to(device)
        gradient = (1e-2 * torch.randn(SAMPLES, 3, dtype=real, generator=g)).to(device)
        places = (0.1 * torch.randn(points, 3, dtype=real, generator=g)).to(device)
        b1.requires_grad_(), gradient.requires_grad_()

        def play():
            return mr.spinors(b1, 4e-6, gradient=gradient, positions=places)

        def both():
            a, b = play()
            (a * b).abs().sum().backward()

        both()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        repeats = 20 if device == "cuda" or points < 1000 else 3
        t = timed(play, repeats), timed(both, repeats)
        peak = (
            (torch.cuda.max_memory_allocated() - before) / 2**20
            if device == "cuda"
            else 0
        )
        print(
            f"{points:6} points {str(dtype)[6:]:10} forward {t[0]:8.2f}  with backward {t[1]:8.2f}  peak {peak:.1f} MiB",
            flush=True,
        )
