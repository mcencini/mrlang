"""Times of the C++ solver loops against the same loops in PyTorch, and of
ADMM's settings against the error they leave.

    python src/tests/bench_solvers.py cpu|cuda
"""

# ruff: noqa: B023, E402, E501, F821, UP038

import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _native

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
CUDA = DEVICE == "cuda"
LIBRARY = _native.library


def cplx(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(DEVICE)


def timed(f, repeats=7):
    """Median milliseconds, and MiB allocated beyond what was there."""
    f()
    f()
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        if CUDA:
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    peak = (torch.cuda.max_memory_allocated() - before) / 2**20 if CUDA else 0.0
    return statistics.median(times), peak


def problem(shape):
    maps = cplx(8, *shape, seed=1)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = torch.rand(shape, generator=torch.Generator().manual_seed(2)) < 0.4
    A = mr.Sense(maps, mask=mask.to(DEVICE))
    x = torch.zeros(shape, dtype=torch.complex64, device=DEVICE)
    x[tuple(slice(n // 4, 3 * n // 4) for n in shape)] = 1.0
    x[tuple(slice(n // 3, n // 2) for n in shape)] = 2.0j
    noise = 0.02 * cplx(8, *shape, seed=3)
    return A, A.H(A(x) + noise * mask.to(DEVICE)), x


P = mr.priors
for shape in ((64, 64), (256, 256), (64, 64, 64)):
    A, b, _ = problem(shape)
    axes = tuple(range(-len(shape), 0))
    tv = P.TotalVariation(axes, 0.01)
    cases = {
        "fista, wavelet, 30": lambda: mr.fista(
            A.N, b, P.Wavelet(axes, 0.01), step=0.9, iters=30
        ),
        "admm, TV, 10": lambda: mr.admm(A.N, b, tv, iters=10),
        "admm, TV, 10, dynamic rho": lambda: mr.admm(
            A.N, b, tv, iters=10, dynamic_rho=True
        ),
        "admm, L1, 10": lambda: mr.admm(A.N, b, P.L1(0.01), iters=10),
        "max_eig, 30": lambda: mr.max_eig(A.N, b),
    }
    for name, solve in cases.items():
        with torch.no_grad():
            fast = timed(solve)
            got = solve()
            _native.library = lambda like: None
            slow = timed(solve)
            want = solve()
            _native.library = LIBRARY
        off = (
            abs(got - want) / abs(want)
            if isinstance(got, float)
            else torch.linalg.vector_norm(got - want) / torch.linalg.vector_norm(want)
        )
        print(
            f"{'x'.join(map(str, shape)):10} {name:26} C++ {fast[0]:7.1f} ms {fast[1]:6.1f} MiB   Python {slow[0]:7.1f} ms {slow[1]:6.1f} MiB   differ {off:.0e}",
            flush=True,
        )

print(
    "\nADMM, TV, 256x256: iterations until the image is within 1 % and 0.1 % of the solution"
)
A, b, _ = problem((256, 256))
tv = P.TotalVariation((-2, -1), 0.01)
with torch.no_grad():
    best = mr.admm(A.N, b, tv, iters=3000, rho=0.1, cg_iters=30, cg_tol=1e-6)
    size = torch.linalg.vector_norm(best)
    for label, options in {
        "defaults": {},
        "cg_tol 1e-3": {"cg_tol": 1e-3},
        "alpha 1, 5 CG steps, no tolerance": {
            "alpha": 1.0,
            "cg_iters": 5,
            "cg_tol": 0.0,
        },
        "5 CG steps, no tolerance": {"cg_iters": 5, "cg_tol": 0.0},
        "3 CG steps, no tolerance": {"cg_iters": 3, "cg_tol": 0.0},
        "5 CG steps, 1e-3": {"cg_iters": 5, "cg_tol": 1e-3},
        "dynamic rho": {"dynamic_rho": True},
        "dynamic rho, 5 CG steps, no tolerance": {
            "dynamic_rho": True,
            "cg_iters": 5,
            "cg_tol": 0.0,
        },
    }.items():
        errors = []
        mr.admm(
            A.N,
            b,
            tv,
            iters=300,
            monitor=lambda i, x: errors.append(
                torch.linalg.vector_norm(x - best) / size
            ),
            **options,
        )
        errors = [float(e) for e in errors]
        text = ""
        for goal in (1e-2, 1e-3):
            k = next((i + 1 for i, e in enumerate(errors) if e < goal), None)
            text += (
                "   not in 300      "
                if k is None
                else f"   {k:3d} its {timed(lambda: mr.admm(A.N, b, tv, iters=k, **options), 5)[0]:7.1f} ms"
            )
        print(f"  {label:40}{text}", flush=True)
