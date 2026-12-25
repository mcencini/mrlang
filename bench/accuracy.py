"""Time to a given accuracy instead of time a step: mrlang and bartorch (BART) on the
same operator, the same data and the same penalty.

    python bench/accuracy.py [case ...] [--n 256] [--only mrlang]

The error is the distance to the converged solution of the same problem, found by
mrlang; ``--check`` has bartorch find its own and prints how far apart the two are.
The number of steps grows until the error is below 1, 0.3 and 0.1 %, or a solve takes
``--most`` seconds.  What is made once for an operator (plans, the Toeplitz function)
is listed apart, and so is the peak of resident memory of the solve, taken in a process
of its own (``--peak``).
"""

import argparse
import itertools
import math
import subprocess
import sys
import time

import mrlang as mr
import torch
from bartorch import linop, optim
from bartorch import priors as ref
from infimal import measured
from mrlang import _solvers

P, S = mr.priors, (-2, -1)
TOLERANCES = (1e-2, 3e-3, 1e-3)
FRAMES, RANK, COILS = 48, 4, 8
STEPS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 23, 26, 30, 35, 40, 45, 50]
STEPS += [60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 250, 300, 400]


def spokes(n, count, first=0):
    angle = (torch.arange(count) + first) * math.pi * (math.sqrt(5) - 1) / 2
    r = torch.linspace(-n / 2, n / 2, 2 * n)
    return torch.stack([r * angle.cos()[:, None], r * angle.sin()[:, None]], -1)


def scene(n):
    """Overlapping ellipses with a slow phase, eight smooth maps, decay curves."""
    axis = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    parts = [(0, 0, 0.85, 0.7, 1.0), (0, 0, 0.75, 0.6, -0.4)]
    parts += [(-0.2, 0.2, 0.2, 0.3, 0.5), (0.3, -0.2, 0.1, 0.25, 0.7)]
    parts += [(0.35, 0.3, 0.06, 0.06, 0.9)]
    parts += [(-0.45, -0.1, 0.03, 0.2, 0.8), (0.1, 0.05, 0.02, 0.02, 1.0)]
    inside = [((y - a) / c) ** 2 + ((x - b) / d) ** 2 < 1 for a, b, c, d, _ in parts]
    phase = torch.polar(torch.ones(n, n), 0.8 * x + 0.5 * y * x)
    pieces = torch.stack([v * i for (*_, v), i in zip(parts, inside, strict=True)])
    angle = 2 * math.pi * torch.arange(COILS)[:, None, None] / COILS
    near = torch.exp(-((x - angle.cos()) ** 2 + (y - angle.sin()) ** 2) / 1.2)
    maps = torch.polar(near, angle + y * angle.cos())
    t = torch.linspace(0, 1, FRAMES)
    curves = torch.exp(-t[:, None] * torch.linspace(0.3, 6, 40))
    basis = torch.linalg.svd(curves, full_matrices=False)[0][:, :RANK].T.contiguous()
    decay = torch.exp(-t[:, None] * torch.linspace(0.5, 5, len(parts)))
    series = torch.einsum("kt,tp,pyx->kyx", basis, decay, pieces) * phase
    maps = maps / maps.abs().square().sum(0).sqrt()
    return pieces.sum(0) * phase, series, maps, basis


def encodings(n, radial, subspace):
    """The operator of either library, each as a function, and the image."""
    x, series, maps, basis = scene(n)
    g = torch.Generator().manual_seed(0)
    more = {"basis": basis} if subspace else {}
    if radial:
        traj = spokes(n, n // 4)
        if subspace:
            traj = torch.stack([spokes(n, 4, 4 * t) for t in range(FRAMES)])
        A = mr.Sense(maps, traj=traj, **more)
        top = mr.max_eig(A.N, series if subspace else x)
        w = torch.full(traj.shape[:-1], float(top) ** -0.5)

        def ours():
            return mr.Sense(maps, traj=traj, weights=w, **more)

    else:
        lines = torch.rand((FRAMES, n, 1) if subspace else (n, 1), generator=g)
        # a density that falls off from the centre, as in compressed sensing
        k = torch.linspace(-1, 1, n)[:, None].abs()
        mask = (lines < (1 - k) ** 3 + 0.1).float()
        if not subspace:
            mask[n // 2 - 8 : n // 2 + 8] = 1

        def ours():
            return mr.Sense(maps, mask=mask, **more)

    def theirs():
        shape = (RANK, n, n) if subspace else (n, n)
        extra = {"basis": basis.cfloat()} if subspace else {}
        if radial:
            return linop.NoncartesianSense(maps, shape, traj=traj, weights=w, **extra)
        return linop.CartesianSense(maps, shape, pattern=mask, **extra)

    return ours, theirs, series if subspace else x


def terms(kind, weight, module):
    if kind == "wavelet":
        return module.Wavelet(S, weight, randshift=False)
    if kind == "llr":
        return module.LocallyLowRank(S, weight, 0, block=8, randshift=False)
    name = {"tv": "TotalVariation", "tgv": "TotalGeneralizedVariation"}[kind]
    return getattr(module, name)(S, weight)


CASES = {
    "cg": ("cg", None, 1e-3),
    "fista-wavelet": ("fista", "wavelet", 2e-3),
    "fista-llr": ("fista", "llr", 2e-2),
    "admm-tv": ("admm", "tv", 2e-3),
    "admm-tgv": ("admm", "tgv", 2e-3),
    "admm-wavelet": ("admm", "wavelet", 2e-3),
    "admm-llr": ("admm", "llr", 2e-2),
}


def solvers(solver, kind, weight, A, B, b, y):
    """name -> (what is made once, solve(steps))"""
    if solver == "cg":
        yield "bartorch", None, lambda _, n: optim.cg(y, B, weight, maxiter=n)
        yield "mrlang", None, lambda _, n: mr.cg(A.N, b, lam=weight, iters=n)
        yield (
            "mrlang circulant",
            lambda: mr.Circulant(A),
            lambda m, n: mr.cg(A.N, b, lam=weight, iters=n, precond=m),
        )
    elif solver == "fista":
        r, p = terms(kind, weight, ref), terms(kind, weight, P)
        yield (
            "bartorch",
            None,
            lambda _, n: optim.fista(y, B, r, maxiter=n, step=0.95, eigen=True),
        )
        yield "mrlang", None, lambda _, n: mr.fista(A.N, b, p, iters=n)
    else:
        r, p = terms(kind, weight, ref), terms(kind, weight, P)
        fits = _solvers._fitting_rho(A.N, b, [p], b.device)
        # BART counts linear steps
        for who, r_ in (("bartorch, rho 0.5", 0.5), ("bartorch, our rho", fits)):
            yield (
                who,
                None,
                lambda _, n, r_=r_: optim.admm(
                    y, B, r, maxiter=10 * n, rho=r_, cg_maxiter=10
                ),
            )
        yield "mrlang", None, lambda _, n: mr.admm(A.N, b, p, iters=n)
        yield (
            "mrlang circulant",
            lambda: mr.Circulant(A),
            lambda m, n: mr.admm(A.N, b, p, iters=n, precond=m),
        )


def clock(f, repeats=1):
    best = math.inf
    for _ in range(repeats):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return out, 1e3 * best


def case(name, radial, subspace, a):
    solver, kind, weight = CASES[name]
    ours, theirs, x = encodings(a.n, radial, subspace)
    g = torch.Generator().manual_seed(1)

    def make(f, normal):
        A = f()
        normal(A)
        return A

    A, first = clock(lambda: make(ours, lambda A: A.N(x)))
    B, second = clock(lambda: make(theirs, lambda B: B.normal(x)))
    y = A(x)
    noise = torch.randn(y.shape, dtype=y.dtype, generator=g)
    y = y + 0.05 * y.norm() / noise.norm() * noise * (y != 0)
    b = A.H(y)
    given = list(solvers(solver, kind, weight, A, B, b, y.contiguous()))
    reference = next(f for n, _, f in given if n == "mrlang")
    every = dict((n, (m, f)) for n, m, f in given if a.only in ("", n))
    if a.peak:
        made, solve = every[a.peak]
        made = made and made()
        _, _, peak = measured(lambda: solve(made, a.peak_steps), "cpu")
        print(f"{peak:.0f}")
        return
    print(f"\n{name}, {'radial' if radial else 'Cartesian'}", end="")
    print(f"{', 4 coefficients' if subspace else ''}; ", end="")
    print(f"operator {first:.0f} ms, bartorch's {second:.0f}")
    many = {"cg": 300, "fista": 1000, "admm": 600}[solver]
    base = reference(None, many)
    if a.check:
        other = next(f for n, _, f in reversed(given) if "bartorch" in n)(None, many)
        print(f"  solutions apart {float((base - other).norm() / base.norm()):.1e}")
    for who, (made, solve) in every.items():
        made, once = clock(made) if made else (None, 0.0)
        left, found = list(TOLERANCES), []
        for n in STEPS:
            out, t = clock(lambda n=n, solve=solve, made=made: solve(made, n))
            error = float((out - base).norm() / base.norm())
            if error < left[0]:
                t = min(
                    t,
                    clock(
                        lambda n=n, solve=solve, made=made: solve(made, n), a.repeats
                    )[1],
                )
            while left and error < left[0]:
                found.append(f"{t:6.0f} ({n})")
                left.pop(0)
            if not left or t > 1e3 * a.most:
                break
        found += [f"> {t:.0f}"] * len(left)
        command = [sys.executable, __file__, name, "--n", str(a.n)]
        command += ["--peak", who, "--grid", f"{int(radial)}{int(subspace)}"]
        command += ["--peak-steps", str(min(n, 20))]
        peak = subprocess.run(command, capture_output=True, text=True, check=True)
        print(f"  {who:18s} {'  '.join(f'{f:>12s}' for f in found)}", end="")
        print(f"  {peak.stdout.split()[-1]:>5s} MiB, once {once:.0f} ms", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("cases", nargs="*", default=list(CASES))
    q.add_argument("--n", type=int, default=256)
    q.add_argument("--repeats", type=int, default=2)
    q.add_argument("--most", type=float, default=20.0)
    q.add_argument("--check", action="store_true")
    q.add_argument("--only", default="")
    q.add_argument("--grid", default="", help="two digits: radial, subspace")
    q.add_argument("--peak", default="")
    q.add_argument("--peak-steps", type=int, default=20)
    a = q.parse_args()
    with torch.no_grad():
        for name, radial, subspace in itertools.product(a.cases, (0, 1), (0, 1)):
            if a.grid in ("", f"{radial}{subspace}"):
                if name.endswith("llr") and not subspace:
                    continue
                case(name, radial, subspace, a)


if __name__ == "__main__":
    main()
