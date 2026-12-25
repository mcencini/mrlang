"""ADMM off the grid with the circulant it makes itself and without: time, the
distance to the converged image, and the peak of memory beside the data.

    python bench/preconditioned.py 96 [--device cuda] [--rank 3] [--card 8]

Three-dimensional radial data, total variation.  ``--card``: GiB of the card that
may be used.
"""

import argparse
import math

import mrlang as mr
import torch
from infimal import measured

SPATIAL = (-3, -2, -1)


def scene(n: int, coils: int, rank: int, device: str):
    """The normal operator, less its largest eigenvalue, and its data."""
    line = torch.linspace(-1, 1, n)
    z, y, x = torch.meshgrid(line, line, line, indexing="ij")
    image = (x**2 + y**2 + z**2 < 0.7).float()
    image += 0.5 * ((x - 0.2) ** 2 + y**2 + z**2 < 0.1)
    maps = torch.empty(coils, n, n, n, dtype=torch.complex64)
    for c in range(coils):
        far = (x - math.cos(c)) ** 2 + (y - math.sin(c)) ** 2 + (z - c % 2 + 0.5) ** 2
        maps[c] = torch.polar(torch.exp(-far / 1.5), c * x)
    maps /= maps.abs().square().sum(0).sqrt()

    def rays(count: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        way = torch.randn(count, 1, 3, generator=g)
        way /= way.norm(dim=-1, keepdim=True)
        return torch.linspace(-n / 2, n / 2, 2 * n)[:, None] * way

    image = image.to(torch.complex64)
    if rank == 1:
        A = mr.Sense(maps.to(device), traj=rays(n * n // 6, 0).to(device))
    else:
        t = torch.linspace(0, 1, 12)
        basis = torch.linalg.qr(torch.stack([t**k for k in range(rank)], 1))[0]
        traj = torch.stack([rays(n * n // 40, i) for i in range(len(t))])
        basis = basis.T.contiguous().to(device)
        A = mr.Sense(maps.to(device), traj=traj.to(device), basis=basis)
        image = torch.stack([0.3**k * image for k in range(rank)])
    image = image.to(device)
    N = (1 / float(mr.max_eig(A.N, image))) * A.N
    return N, N(image)


def solves(N, b, a) -> None:
    prior = mr.priors.TotalVariation(SPATIAL, 2e-3)
    with torch.no_grad():
        best = mr.admm(N, b, prior, iters=a.reference)
        for precond in ("auto", None, "auto", None):
            for iters in a.iters:

                def run(iters=iters, precond=precond):
                    return mr.admm(N, b, prior, iters=iters, precond=precond)

                x, t, peak = measured(run, a.device)
                shown(precond, f"{iters:3d} iterations", x, best, t, peak)


def layers(N, b, a) -> None:
    """Steps of ADMM as the layers of a network with a learned ``rho``."""
    prior = mr.priors.TotalVariation(SPATIAL, 2e-3)

    def network(**how):
        return mr.Unrolled(mr.ADMMBlock(prior, **how), a.layers)

    with torch.no_grad():
        best = network(cg_iters=100, cg_tol=1e-7)(N, b)
    N._kept.pop((torch.device(b.device), "circulant"), None)  # counted below
    for precond in (None, "auto") * a.repeats:
        model = network(precond=precond).requires_grad_()
        for train in (False, True):

            def run(model=model, train=train):
                with torch.set_grad_enabled(train):
                    x = model(N, b)
                if train:
                    x.abs().square().sum().backward()
                return x.detach()

            x, t, peak = measured(run, a.device)
            what = f"{a.layers:3d} layers, {'training' if train else 'forward '}"
            shown(precond, what, x, best, t, peak)


def shown(precond, what: str, x, best, t: float, peak: float) -> None:
    who = "circulant" if precond else "plain"
    far = float((x - best).norm() / best.norm())
    print(
        f"{who:9s} {what} {1e3 * t:8.0f} ms {100 * far:7.3f} % {peak:6.0f} MiB",
        flush=True,
    )


def main() -> None:
    q = argparse.ArgumentParser()
    q.add_argument("n", type=int)
    q.add_argument("--coils", type=int, default=6)
    q.add_argument("--rank", type=int, default=1)
    q.add_argument("--device", default="cpu")
    q.add_argument("--card", type=float, default=0.0)
    q.add_argument("--iters", type=int, nargs="*", default=[10, 30])
    q.add_argument("--layers", type=int, default=0, help="of a network, instead")
    q.add_argument("--repeats", type=int, default=2)
    q.add_argument("--reference", type=int, default=150)
    a = q.parse_args()
    if a.card:
        total = torch.cuda.mem_get_info()[0]
        kept = torch.empty(
            int(total - a.card * 2**30), dtype=torch.uint8, device="cuda"
        )
    with torch.no_grad():
        N, b = scene(a.n, a.coils, a.rank, a.device)
        N(b)
    (layers if a.layers else solves)(N, b, a)
    if a.card:
        del kept


if __name__ == "__main__":
    main()
