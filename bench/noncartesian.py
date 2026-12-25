"""Whole reconstructions of radial and spiral data in 3-D: what a step costs beside the
transforms, in time and in memory.

    python bench/noncartesian.py wavelet radial 128 --rank 4
    python bench/noncartesian.py tv spiral 96x128x160 --budget 300M
    python bench/noncartesian.py llr radial 256 --rank 4 --device cuda

One case a process.  ``normal`` is A.N alone, on the same operator; ``step`` one
iteration of FISTA, or one of ADMM with ``--inner`` steps of conjugate gradients.  The
peaks are what a call adds to the memory held before, plans and the Toeplitz function
included for the first ``normal``, not for the solve.
"""

import argparse
import math
import os
import time

import mrlang as mr
import torch
from solves import Peak


def directions(count):
    """Golden means in 3-D (Chan et al., MRM 2009)."""
    k = torch.arange(count, dtype=torch.float64)
    z = 2 * ((k * 0.4656) % 1) - 1
    a = 2 * math.pi * ((k * 0.6823) % 1)
    r = (1 - z * z).sqrt()
    return torch.stack([z, r * a.sin(), r * a.cos()], -1)


def trajectory(kind, shape, samples):
    """About ``samples`` for each voxel, (shots, readout, 3), in cycles a field of view."""
    n = max(shape)
    half = torch.tensor(shape, dtype=torch.float64) / 2
    if kind == "radial":
        read = 2 * n
        shots = max(8, round(samples * math.prod(shape) / read))
        k = torch.linspace(-1, 1, read, dtype=torch.float64)[:, None]
        k = k * directions(shots)[:, None]
        density = k.square().sum(-1)
    else:
        read = 8 * n
        shots = max(8, round(samples * math.prod(shape) / read))
        t = torch.linspace(0, 1, read, dtype=torch.float64)
        turn = 2 * math.pi * 16 * t
        d = directions(shots)
        side = torch.linalg.cross(d, torch.tensor([0.31, 0.57, 0.76]).double()[None])
        side = side / side.norm(dim=-1, keepdim=True)
        up = torch.linalg.cross(d, side)
        k = t[:, None] * (
            turn.cos()[:, None] * side[:, None] + turn.sin()[:, None] * up[:, None]
        )
        density = k.square().sum(-1)
    return (k * half * 0.999).float(), (density + 1e-3).sqrt().float()


def problem(a, shape):
    frames = 24
    torch.manual_seed(1)
    axes = [torch.linspace(-1, 1, n) for n in shape]
    grid = torch.meshgrid(*axes, indexing="ij")
    r2 = sum(g.square() for g in grid)
    image = (r2 < 0.7).to(torch.complex64) + 0.5 * (r2 < 0.2)
    maps = []
    for c in range(a.coils):
        at = 2 * math.pi * c / a.coils
        off = (grid[1] - math.cos(at)) ** 2 + (grid[2] - math.sin(at)) ** 2
        maps.append(torch.polar(torch.exp(-off / 1.5), at + grid[0]))
    maps = torch.stack(maps)
    maps = maps / maps.abs().square().sum(0).sqrt()
    k, w = trajectory(a.kind, shape, a.samples)
    more = {}
    if a.rank:
        t = torch.linspace(0, 1, frames)
        curves = torch.exp(-t[:, None] * torch.linspace(0.3, 6, 40))
        basis = torch.linalg.svd(curves, full_matrices=False)[0][:, : a.rank]
        more["basis"] = basis.T.contiguous().to(a.device)
        shots = len(k) // frames
        k = k[: shots * frames].unflatten(0, (shots, frames)).transpose(0, 1)
        w = w[: shots * frames].unflatten(0, (shots, frames)).transpose(0, 1)
        k, w = k.contiguous(), w.contiguous()
        image = image * torch.tensor([1.0, 0.4, 0.2, 0.1])[: a.rank].reshape(
            -1, 1, 1, 1
        )
    if a.toeplitz is not None:
        more["toeplitz"] = {"yes": True, "no": False}.get(a.toeplitz, a.toeplitz)
    given = (maps.to(a.device),), {"traj": k.to(a.device), **more}
    A = mr.Sense(*given[0], weights=w.to(a.device), **given[1])
    top = float(mr.max_eig(A.N, image.to(a.device), iters=5)) * 1.1
    w = w / math.sqrt(top)
    A = mr.Sense(*given[0], weights=w.to(a.device), **given[1])
    return A, image.to(a.device)


def solve(a, A, b, iters):
    P, S = mr.priors, (-3, -2, -1)
    if a.prior == "cg":
        return mr.cg(A.N, b, lam=1e-3, iters=iters, tol=0)
    if a.prior == "tv":
        given = {"rho": 0.5, "cg_iters": a.inner, "cg_tol": 0, "precond": None}
        if a.default:
            given = {}
        return mr.admm(A.N, b, P.TotalVariation(S, 1e-3), iters=iters, **given)
    prior = P.Wavelet(S, 1e-3)
    if a.prior == "llr":
        prior = P.LocallyLowRank(S, 1e-3, 0, block=8)
    pqr = "optimized" if a.default else (1, 1, 4)
    return mr.fista(A.N, b, prior, step=0.9, iters=iters, pqr=pqr)


def best(f, device, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        if device != "cpu":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return 1e3 * min(times)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("prior", choices=["cg", "wavelet", "tv", "llr"])
    q.add_argument("kind", choices=["radial", "spiral"])
    q.add_argument("size", help="128 or 96x128x160")
    q.add_argument("--rank", type=int, default=0)
    q.add_argument("--coils", type=int, default=6)
    q.add_argument("--samples", type=float, default=0.5, help="for each voxel")
    q.add_argument("--iters", type=int, default=4)
    q.add_argument("--inner", type=int, default=2)
    q.add_argument("--default", action="store_true", help="ADMM and FISTA as they come")
    q.add_argument("--toeplitz", help="yes, no, or a schedule")
    q.add_argument("--budget")
    q.add_argument("--device", default="cpu")
    a = q.parse_args()
    shape = tuple(int(n) for n in a.size.split("x"))
    shape = shape * 3 if len(shape) == 1 else shape
    with torch.no_grad(), mr.memory(budget=a.budget):
        A, x = problem(a, shape)
        with Peak(a.device) as first:
            b = A.N(x)
        with Peak(a.device) as again:
            normal = best(lambda: A.N(x), a.device)
        with Peak(a.device) as peak:
            solve(a, A, b, a.iters)
        short = best(lambda: solve(a, A, b, 1), a.device)
        long = best(lambda: solve(a, A, b, 1 + a.iters), a.device, 2)
    step = (long - short) / a.iters
    products = a.inner if a.prior == "tv" else 1
    image = b.numel() * 8 / 2**20
    print(
        f"{a.prior:7s} {a.kind} {a.size} rank {a.rank or 1} budget {a.budget}: "
        f"normal {normal:.0f} ms, {again.bytes >> 20} MiB "
        f"({first.bytes >> 20} with the plan); step {step:.0f} ms = {products} normals"
        f" + {step - products * normal:.0f}, solve {peak.bytes >> 20} MiB"
        f" ({image:.0f} an image)",
        flush=True,
    )


if __name__ == "__main__":
    os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "1048576")
    main()
