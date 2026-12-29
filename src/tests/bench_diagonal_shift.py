"""One fixed shifted diagonal problem per size, one CPU worker, warm kernels."""

import argparse
import json
import statistics
import time

import mrlang as mr
import torch
from mrlang._diagonal import shifted


def compare(n, repeats=6, *, coils=False):
    gen = torch.Generator().manual_seed(259)
    if coils:
        w = torch.randn(8, n, n, generator=gen, dtype=torch.complex64) / 8**0.5
        b = torch.randn(4, n, n, generator=gen, dtype=torch.complex64)
        encoding = mr.Coils
    else:
        w = torch.rand(n, 1, generator=gen) * (1 + 1j)
        b = torch.randn(n, n, generator=gen, dtype=torch.complex64)
        encoding = mr.Diagonal
    lam, tol = 0.125, 1e-5
    times = {"cg": [], "direct": []}
    worst = 0
    for i in range(repeats + 1):
        for method in reversed(times) if i % 2 else times:
            start = time.perf_counter()
            a = encoding(w, b.shape)
            if method == "direct":
                x = shifted(a, b, lam=lam)
            else:
                x = mr.cg(a.N, b, lam=lam, tol=tol, iters=100)
            elapsed = time.perf_counter() - start
            error = float((a.H(a(x)) + lam * x - b).norm() / b.norm())
            if not error <= tol:
                raise RuntimeError(f"{method} missed the original residual: {error}")
            worst = max(worst, error)
            if i:
                times[method].append(elapsed * 1000)
    return dict(
        n=n,
        worst_residual=worst,
        samples_ms=times,
        median_ms={k: statistics.median(v) for k, v in times.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coils", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for size in (128, 256, 512):
        print(json.dumps(compare(size, coils=args.coils), allow_nan=False), flush=True)
