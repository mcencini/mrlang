"""What the accuracy of the transforms costs, and what it buys: ``A^H y``, the
Toeplitz function and a solve, 3-D radial data with a real temporal basis.

    python src/tests/bench_tolerance.py [cpu|cuda] [n=192] [coils=8] [rank=4]
        [spokes=32] [iters=30] [budget=8G] [only=A^H|function|reference]

Errors are against everything at 1e-6 with an upsampling of 2; the image's is
that of ``iters`` steps of conjugate gradients with one of the two varied and
the other as in that reference.
"""

import contextlib
import math
import sys
import time

import mrlang as mr
import torch
from card_memory import peak
from mrlang import _nufft

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cpu")
n, coils, rank, spokes, iters = (
    int(given.get(name, value))
    for name, value in dict(n=192, coils=8, rank=4, spokes=32, iters=30).items()
)
only = given.get("only", "")
SETTINGS = [(1e-3, 1.25), (3e-4, 1.25), (1e-4, 1.25), (1e-5, 1.25), (1e-5, 2.0)]
BEST = (1e-6, 2.0)


def problem(frames=200):
    """Maps, trajectory, basis and samples of a smooth object."""
    t = torch.arange(1, frames + 1) / frames * 1.5
    signals = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
    basis = torch.linalg.svd(signals, full_matrices=False)[2][:rank].contiguous()
    i = torch.arange(frames * spokes) + 0.5
    z, a = 1 - 2 * i / len(i), i * math.pi * (1 + math.sqrt(5))
    r = (torch.arange(2 * n) - n) / 2
    d = torch.stack([(1 - z**2).sqrt() * a.cos(), (1 - z**2).sqrt() * a.sin(), z], -1)
    traj = (d[:, None] * r[:, None]).reshape(frames, spokes * 2 * n, 3)
    g = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n)] * 3, indexing="ij"))
    maps = torch.empty(coils, n, n, n, dtype=torch.complex64)
    for c in range(coils):
        a = 2 * math.pi * c / coils
        at = torch.tensor([0.6 * (-1) ** c, math.sin(a), math.cos(a)])
        far = ((g - at[:, None, None, None]) ** 2).sum(0)
        maps[c] = torch.polar((-far / 1.5).exp(), g[0] * math.cos(a) + g[1])
    maps /= maps.abs().square().sum(0).sqrt()
    x = torch.zeros(rank, n, n, n, dtype=torch.complex64)
    for c, (at, size) in enumerate([(0.0, 0.8), (0.2, 0.5), (-0.3, 0.3), (0.1, 0.15)]):
        inside = ((g - at) ** 2).sum(0) < size**2
        x[c % rank] += inside * (1.0 - 0.2 * c)
    return maps, traj, basis, x


def seconds(f, repeats=3):
    """Best time of ``f``, what it returns, and its peak on the card."""
    best = math.inf
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = f()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    note = ""
    if device == "cuda":
        kept = torch.cuda.memory_allocated() / 2**20
        note = f"{kept:.0f} + {peak(f)[1]:.0f}"
    return best, out, note


def off(x, y):
    return float((x - y).norm() / y.norm())


def main():
    maps, traj, basis, x = problem()
    maps, traj, basis = (a.to(device) for a in (maps, traj, basis))
    samples = traj.shape[0] * traj.shape[1]
    print(f"{device}, {n}^3, {coils} coils, rank {rank}, {samples / 1e6:.1f} M samples")

    def encoding(how):
        return mr.Sense(
            maps, traj=traj, basis=basis, tolerance=how[0], upsampling=how[1]
        )

    def normal(how):
        """The normal operator with its function made, by a first use."""
        _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = how
        _nufft._FUNCTIONS.clear()  # or an equal one alive would be shared
        N = encoding(BEST).N
        N(zero)
        return N

    zero = torch.zeros(rank, n, n, n, dtype=torch.complex64, device=device)
    y = encoding(BEST)(x.to(device))
    del x

    def solve(N, b):
        return mr.cg(N, b, lam=lam, iters=iters, tol=0.0)

    b = encoding(BEST).H(y)
    N = normal(BEST)
    v = b / b.norm()
    for _ in range(10):
        v = N(v)
        lam = float(v.norm())
        v /= lam
    lam *= 1e-2
    del v
    once, _, taken = seconds(lambda: N(b), 5)
    print(f"normal operator {1e3 * once:.1f} ms, peak {taken} MiB (kept + added)")
    took, exact, taken = seconds(lambda: solve(N, b), 1)
    print(f"{iters} steps of cg {took:.2f} s, peak {taken} MiB")
    print("| varies | tolerance, upsampling | s | peak MiB | its error | image's |")
    print("|---" * 6 + "|", flush=True)
    for how in (*SETTINGS, BEST):
        if only in "A^H y":
            A = encoding(how)
            took, this, taken = seconds(lambda: A.H(y))  # noqa: B023
            errors = f"{off(this, b):.1e} | {off(solve(N, this), exact):.1e}"
            print(
                f"| A^H y | {how[0]:g}, {how[1]:g} | {took:.3f} | {taken} | {errors} |"
            )
            del A, this
    reference = N(b)
    N = None
    for how in (*SETTINGS, BEST):
        if only in "function":
            took, M, taken = seconds(lambda: normal(how))  # noqa: B023
            errors = f"{off(M(b), reference):.1e} | {off(solve(M, b), exact):.1e}"
            text = f"{how[0]:g}, {how[1]:g} | {took:.3f} | {taken} | {errors}"
            print(f"| function + one use | {text} |", flush=True)
            del M


budget = given.get("budget")
with mr.memory(budget=budget) if budget else contextlib.nullcontext():
    main()
