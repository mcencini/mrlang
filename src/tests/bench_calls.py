# ruff: noqa: B023, E402, E501, F821, UP038
"""What a call costs before any arithmetic: small arrays, one thread.

    python src/tests/bench_calls.py [cpu|cuda]
"""

import sys
import time

import mrlang as mr
import torch
from card_memory import peaks

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"


def micros(f, n=2000, repeats=9):
    f()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(n):
            f()
        best = min(best, time.perf_counter() - start)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
    return best / n * 1e6


def main():
    torch.set_num_threads(1)
    shape = (8, 8)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(DEVICE)
    maps = torch.randn(2, *shape, dtype=torch.complex64, generator=g).to(DEVICE)
    A = mr.Sense(maps, mask=(torch.rand(shape, generator=g) > 0.4).to(DEVICE))
    D = mr.Diagonal(torch.rand(shape, generator=g).to(DEVICE), shape)
    recorded = x.clone().requires_grad_()
    tv = mr.priors.TotalVariation((-2, -1), 0.1)
    p = torch.rand(8, device=DEVICE)
    for name, f in {
        "torch: x * x": lambda: x * x,
        "Diagonal": lambda: D(x),
        "Sense.N": lambda: A.N(x),
        "Sense.N, recorded for a gradient": lambda: A.N(recorded),
        "cg, 1 iteration": lambda: mr.cg(A.N, x, lam=0.1, iters=1),
        "cg, 11 iterations": lambda: mr.cg(A.N, x, lam=0.1, iters=11),
        "fista with L1, 1 iteration": lambda: mr.fista(
            A.N, x, mr.priors.L1(0.1), step=0.1, iters=1
        ),
        "admm with TV, 1 iteration": lambda: mr.admm(A.N, x, tv, iters=1, cg_iters=1),
        "adam, 10 steps of 8 numbers": lambda: mr.adam(
            lambda v: (v - p).square().sum(), p, step=0.1, iters=10
        ),
    }.items():
        print(
            f"{name:36s} {micros(f, 2000 if 'iter' not in name and 'adam' not in name else 200):8.1f} us{peaks(f, DEVICE)}"
        )


if __name__ == "__main__":
    main()
