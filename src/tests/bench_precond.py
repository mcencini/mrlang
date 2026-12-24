# ruff: noqa: B023, E402, E501, F821, UP038
"""What a preconditioner saves: iterations and time to a given error, with and
without ``mr.Circulant``, and the memory it takes.

    python src/tests/bench_precond.py [cpu|cuda] [quick] [only=radial]

Error: relative to the converged solution of the same problem.  Times include
the solver alone; making the preconditioner is listed apart.
"""

import math
import statistics
import sys
import time

import mrlang as mr
import torch
from card_memory import peaks
from test_precond import disc, fingerprinting, rel, smooth_maps, spokes

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
quick = "quick" in sys.argv
only = next((a[5:] for a in sys.argv if a.startswith("only=")), "")


def timed(f, repeats=5):
    f()
    took = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        out = f()
        if device == "cuda":
            torch.cuda.synchronize()
        took.append(1e3 * (time.perf_counter() - t))
    return statistics.median(took), out


def spiral(n, arms, turns, m=2048, power=1.0):
    t = torch.linspace(0, 1, m) ** power
    a = 2 * math.pi * torch.arange(arms) / arms
    angle = 2 * math.pi * turns * t + a[:, None]
    return torch.stack([n / 2 * t * angle.cos(), n / 2 * t * angle.sin()], -1)


def kooshball(n, count):
    i = torch.arange(count) + 0.5
    z, a = 1 - 2 * i / count, i * math.pi * (1 + math.sqrt(5))
    r = torch.linspace(-n / 2, n / 2, 2 * n)[:, None, None]
    d = torch.stack([(1 - z**2).sqrt() * a.cos(), (1 - z**2).sqrt() * a.sin(), z], -1)
    return (r * d).permute(1, 0, 2)


def problems():
    n, nc = 256, 8
    maps, x = smooth_maps(nc, n, n), disc(n)
    yield (
        "radial 256, 64 spokes",
        mr.Sense(maps.to(device), traj=spokes(n, 64).to(device)),
        x,
    )
    yield (
        "spiral 256, 16 arms",
        mr.Sense(maps.to(device), traj=spiral(n, 16, 8, 4096).to(device)),
        x,
    )
    yield (
        "dense-centre spiral 256, 12 arms",
        mr.Sense(maps.to(device), traj=spiral(n, 12, 10, 4096, 1.5).to(device)),
        x,
    )
    frames, k = 60, 4
    traj = torch.stack([spokes(n, 4, 4 * t) for t in range(frames)])
    curves = torch.exp(
        -torch.linspace(0, 3, frames)[:, None] * torch.linspace(0.3, 3, 40)
    )
    basis = torch.linalg.svd(curves, full_matrices=False)[0][:, :k].T.contiguous()
    series = torch.stack([x, 0.4 * x.flip(0), 0.2 * x.T, 0.1 * x])
    yield (
        "subspace 256, 4 coefficients",
        mr.Sense(maps.to(device), traj=traj.to(device), basis=basis.to(device)),
        series,
    )
    m = 64
    maps3 = smooth_maps(nc, m, m)[:, None].expand(nc, m, m, m).contiguous()
    vol = disc(m)[None] * disc(m).real.amax(0)[:, None, None]
    yield (
        "3-D radial 64, 1200 spokes",
        mr.Sense(maps3.to(device), traj=kooshball(m, 1200).to(device)),
        vol,
    )


def first(errors, goal):
    return next((i + 1 for i, e in enumerate(errors) if e < goal), None)


def line(name, goal, its, applied, ms, extra=""):
    print(
        f"    {name:34s} {goal:.0e}  {its:5d} its {applied:6d} A.N {ms:9.1f} ms{extra}"
    )


for name, A, x in problems():
    if only not in name:
        continue
    b = A.H(A(x.to(device)))
    torch.manual_seed(0)
    top = float(mr.max_eig(A.N, b))
    b = b + A.H(
        0.02
        * float(A(x.to(device)).abs().mean())
        * torch.randn(A.oshape, dtype=b.dtype, device=device)
    )
    A.N(b)
    setup, M = timed(lambda: mr.Circulant(A), 3)
    held = M.spectrum.numel() * M.spectrum.element_size() / 2**20
    one = timed(lambda: A.N(b), 15)[0]
    op = M.inverse(1e-3 * top)
    apply = timed(lambda: op(b), 15)[0]
    print(
        f"{name}: made in {setup:.1f} ms; spectrum {held:.1f} MiB, as much again and one image while solving"
    )
    print(f"    A.N {one:.2f} ms, preconditioner {apply:.2f} ms")
    for lam in (1e-2, 1e-3) if quick else (1e-2, 1e-3, 1e-4):
        lam *= top
        exact = mr.cg(A.N, b, lam=lam, iters=3000, tol=1e-7, precond=M)
        print(f"  cg, lam = {lam / top:.0e} of the largest eigenvalue")
        for label, pc in (("plain", None), ("circulant", M)):
            for goal in (1e-2, 1e-3):
                # The first number of steps that is good enough.
                lo, hi = 0, 1

                def err(i):
                    return rel(
                        mr.cg(A.N, b, lam=lam, iters=i, tol=0.0, precond=pc), exact
                    )

                while err(hi) > goal and hi < 2000:
                    lo, hi = hi, 2 * hi
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    lo, hi = (lo, mid) if err(mid) <= goal else (mid, hi)

                def solve():
                    return mr.cg(A.N, b, lam=lam, iters=hi, tol=0.0, precond=pc)

                line(label, goal, hi, hi + 1, timed(solve)[0], peaks(solve, device))
    axes, size = tuple(range(-M.ndim, 0)), float(b.abs().max())
    priors = {
        "total variation": mr.priors.TotalVariation(axes, 1e-3 * size),
        "wavelet": mr.priors.Wavelet(
            axes, 1e-3 * size, edges="periodic", randshift=False
        ),
    }
    for prior, g in priors.items():
        for rho in (1e-2,) if quick else (1e-1, 1e-2, 1e-3):
            rho *= top
            exact = mr.admm(A.N, b, g, rho=0.03 * top, iters=600, cg_iters=3, precond=M)
            print(f"  admm, {prior}, rho = {rho / top:.0e} of the largest eigenvalue")
            for label, pc, inner in (
                ("plain, 10 steps", None, 10),
                ("plain, 2 steps", None, 2),
                ("circulant, 2 steps", M, 2),
            ):
                errors = []
                how = {"rho": rho, "cg_iters": inner, "precond": pc}
                mr.admm(
                    A.N,
                    b,
                    g,
                    iters=150,
                    monitor=lambda i, x: errors.append(rel(x, exact)),
                    **how,
                )
                for goal in (1e-2, 3e-3):
                    n = first(errors, goal)
                    if n is None:
                        print(
                            f"    {label:34s} {goal:.0e}  not in 150 iterations ({errors[-1]:.1e})"
                        )
                        continue

                    def solve():
                        return mr.admm(A.N, b, g, iters=n, **how)

                    ms = timed(solve, 3)[0]
                    line(
                        label,
                        goal,
                        n,
                        n * (inner + 1),
                        ms,
                        peaks(solve, device) + "  (at most)" * (inner == 10),
                    )
    del A, M, op, exact

if only in "fingerprinting":
    E, M, true, y = fingerprinting("cpu", 128)
    if device == "cuda":  # the encoding is made where its data are
        raise SystemExit
    y = y + 0.01 * float(y.abs().mean()) * torch.randn_like(y)
    C = mr.Circulant(E)
    # The start mr.varpro gives from images of the coefficients.
    b = E.H(y)
    images = mr.cg(E.N, b, lam=1e-3 * float(mr.max_eig(E.N, b)), iters=15, precond=C)
    x0 = mr.varpro(M, images, M.initial(1.0, T1=1000.0, T2=80.0), iters=15)[0]
    J = M.linearize(true)
    print(
        "fingerprinting 128: T1, T2 and amplitude; 10 Gauss-Newton steps from varpro's fit"
    )
    print(f"    joined to a Jacobian in {timed(lambda: C._around(J, 1e-3))[0]:.1f} ms")
    inside = true[2].abs() > 0.1

    def report(label, x, ms=0.0):
        got, want = M.split(x), M.split(true)
        e = [
            ((got[k] - want[k])[inside].abs() / want[k][inside]).median()
            for k in ("T1", "T2")
        ]
        print(
            f"    {label:24s} misfit {rel(E(M(x)), y):.4f}  median error T1 {100 * e[0]:.1f} %, T2 {100 * e[1]:.1f} %  {ms:7.0f} ms"
        )

    report("start", x0)
    for label, pc in (("plain", None), ("circulant", C)):
        for inner in (5, 10, 20, 40):
            how = {"iters": 10, "cg_iters": inner, "precond": pc, "damping": 1e-4}
            ms, x = timed(lambda: mr.gauss_newton(E @ M, y, x0, **how), 1)
            report(f"{label}, {inner} cg steps", x, ms)
