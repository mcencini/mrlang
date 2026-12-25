"""Steps to 3, 1, 0.3 and 0.1 % of the converged image: the momentum of ``mr.fista`` as
it comes ("optimized") against FISTA's.

    python bench/momentum.py radial|spiral|cartesian shape rank prior weight samples

Six coils; wavelets periodic and unshifted, so that there is one solution to reach.  A
weight that is next to nothing leaves many, and neither momentum gets there.
"""

import argparse
import math
import sys

import mrlang as mr
import torch
from noncartesian import problem

LEVELS = (0.03, 0.01, 0.003, 0.001)


def cartesian(shape, rank, samples):
    """Lines along the first axis, denser in the centre, other ones in each frame."""
    axes = [torch.linspace(-1, 1, n) for n in shape]
    grid = torch.meshgrid(*axes, indexing="ij")
    r2 = sum(g * g for g in grid)
    x = (r2 < 0.7).to(torch.complex64) + 0.5 * (r2 < 0.2)
    at = [2 * math.pi * c / 6 for c in range(6)]
    maps = [
        torch.exp(
            -((grid[-2] - math.cos(c)) ** 2 + (grid[-1] - math.sin(c)) ** 2) / 1.5
        )
        * torch.polar(torch.ones(()), grid[0] + c)
        for c in at
    ]
    maps = torch.stack(maps)
    maps = maps / maps.abs().square().sum(0).sqrt()
    frames, sides = 24 if rank else 1, axes[1:]
    away = sum(g * g for g in torch.meshgrid(*sides, indexing="ij")).sqrt()
    dense = (1 - away).clamp(min=0) ** 2 + samples / 3
    mask = (torch.rand(frames, 1, *shape[1:]) < dense * samples / dense.mean()).float()
    if not rank:
        return mr.Sense(maps, mask=mask[0].expand(shape).contiguous()), x
    t = torch.linspace(0, 1, frames)
    curves = torch.exp(-t[:, None] * torch.linspace(0.3, 6, 40))
    basis = torch.linalg.svd(curves, full_matrices=False)[0][:, :rank].T.contiguous()
    x = x * torch.tensor([1.0, 0.4, 0.2, 0.1])[:rank].reshape(-1, *(1,) * len(shape))
    return mr.Sense(maps, mask=mask, basis=basis), x


def main():
    q = argparse.ArgumentParser()
    for name, kind in dict(kind=str, shape=str, rank=int, prior=str).items():
        q.add_argument(name, type=kind)
    q.add_argument("weight", type=float)
    q.add_argument("samples", type=float)
    q.add_argument("--most", type=int, default=150)
    a = q.parse_args()
    a.coils, a.device, a.toeplitz = 6, "cpu", None
    shape = tuple(map(int, a.shape.split("x")))
    torch.manual_seed(1)
    if a.kind == "cartesian":
        A, x = cartesian(shape, a.rank, a.samples)
    else:
        A, x = problem(a, shape)
    y = A(x)
    noise = torch.randn(y.shape, dtype=y.dtype)
    b = A.H(y + 0.05 * y.norm() / math.sqrt(y.numel()) * noise)
    axes = tuple(range(-len(shape), 0))
    if a.prior == "llr":
        prior = mr.priors.LocallyLowRank(axes, a.weight, 0, block=8, randshift=False)
    elif a.prior == "l1":
        prior = mr.priors.L1(a.weight)
    else:
        prior = mr.priors.Wavelet(axes, a.weight, randshift=False, edges="periodic")
    end = mr.fista(A.N, b, prior, iters=1500, pqr="optimized")
    if not end.abs().max() > 0:
        raise SystemExit("the weight leaves nothing of the image")
    said = []
    for pqr in ((1, 1, 4), "optimized"):
        off = []

        def look(i, v, off=off):
            off.append(float((v - end).norm() / end.norm()))

        mr.fista(A.N, b, prior, iters=a.most, pqr=pqr, monitor=look)
        reached = [next((i + 1 for i, e in enumerate(off) if e < s), 0) for s in LEVELS]
        said.append(" ".join(f"{n or f'>{a.most}':>4}" for n in reached))
    print(
        " ".join(sys.argv[1:]), "| FISTA", said[0], "| optimized", said[1], flush=True
    )


if __name__ == "__main__":
    with torch.no_grad():
        main()
