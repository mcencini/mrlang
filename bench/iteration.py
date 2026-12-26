"""One ADMM iteration taken apart: the normal operator, conjugate gradients'
own passes, the prior, and the memory of the whole card.

    python bench/iteration.py --prior lowrank --n 256 --coils 6 --rank 4

Samples on the grid with a temporal basis, as after iGROG.  The solve runs with
two and with six inner steps: a quarter of the difference is a step, what a step
takes beyond the normal is the solver's, and what is left of an iteration
without its steps is the prior with its transform.  One case a process.
"""

import argparse
import time

import mrlang as mr
import torch

PRIORS = {
    "l1": lambda d: mr.priors.L1(1e-3),
    "tv": lambda d: mr.priors.TotalVariation(tuple(range(d - 3, d)), 1e-3),
    "wavelet": lambda d: mr.priors.Wavelet(tuple(range(d - 3, d)), 1e-3),
    "lowrank": lambda d: mr.priors.LocallyLowRank(tuple(range(d - 3, d)), 1e-3),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prior", choices=PRIORS, default="lowrank")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--coils", type=int, default=6)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cuda, shape = a.device != "cpu", (a.n,) * 3
    g = torch.Generator().manual_seed(1)

    def random(*size):
        return torch.randn(*size, dtype=torch.complex64, generator=g).to(a.device)

    frames = 20
    where = torch.randint(0, a.n, (frames, a.n**3 // (2 * frames), 3), generator=g)
    basis = torch.linalg.qr(torch.randn(frames, a.rank, generator=g))[0].T
    maps = random(a.coils, *shape) / a.coils**0.5
    A = mr.Sense(maps, positions=where.to(a.device), basis=basis.to(a.device))
    N, b = A.N, random(a.rank, *shape)
    del A, maps, where

    def timed(f, times=5):
        best = float("inf")
        for _ in range(times):
            start = time.perf_counter()
            f()
            if cuda:
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return 1e3 * best

    with torch.no_grad():
        N(b)
        normal = timed(lambda: N(b))

        def solve(steps, iters=4):
            prior = PRIORS[a.prior](b.dim())
            how = {"rho": 1.0, "cg_iters": steps, "cg_tol": 0.0}
            return mr.admm(N, b, prior, iters=iters, **how)

        solve(2)
        if cuda:
            torch.cuda.empty_cache()
        few, many = (timed(lambda k=k: solve(k), 2) / 4 for k in (2, 6))
    peak = 0
    if cuda:
        free, total = torch.cuda.mem_get_info()
        peak = (total - free) >> 20
    step = (many - few) / 4
    print(
        f"{a.prior} {a.n}^3, {a.coils} coils, rank {a.rank}: normal {normal:.1f} ms, "
        f"a step of cg {step:.1f}, the rest of an iteration {few - 2 * step:.1f}, "
        f"an iteration with 6 steps {many:.1f} ms; card {peak} MiB"
    )


main()
