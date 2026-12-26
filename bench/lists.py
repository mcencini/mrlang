"""The same iterations three ways: ``mr.fista`` or ``mr.admm``, an unrolled network
without a gradient as it runs now, and that with every step on the whole image.

    python bench/lists.py fista l1 128                 # the solver
    python bench/lists.py fista l1 128 --how unrolled
    python bench/lists.py admm network 192 --how steps --device cuda
    python bench/lists.py admm network 192 --how kept --train    # or again, steps

``--train`` takes the gradients of what a block learns too: ``kept``, a few places after
others with their records kept, or ``again``, with every part run a second time.
``network`` is a small one over the planes across the readout.  One case per
process; the memory is what a run adds at its peak, its answer included.
"""

import argparse
import time

import mrlang as mr
import torch
from solves import problem
from stack import Peak

P = mr.priors


def network(device):
    torch.manual_seed(0)
    layers = [torch.nn.Conv2d(2, 16, 3, padding=1), torch.nn.SiLU()]
    layers += [torch.nn.Conv2d(16, 16, 3, padding=1), torch.nn.SiLU()]
    layers += [torch.nn.Conv2d(16, 2, 3, padding=1)]
    net = torch.nn.Sequential(*layers)
    how = {"patch": None, "spatial": 2, "scale": None, "dtype": None}
    return P.ImplicitPrior(mr.Denoiser(net, device=device, **how))


PRIORS = {
    "l1": lambda device: P.L1(1e-3),
    "tv": lambda device: P.TotalVariation((0, 1, 2), 1e-3),
    "tv-planes": lambda device: P.TotalVariation((1, 2), 1e-3),
    "wavelet": lambda device: P.Wavelet((0, 1, 2), 1e-3),
    "wavelet-planes": lambda device: P.Wavelet((1, 2), 1e-3),
    "network": network,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=["fista", "admm"])
    parser.add_argument("prior", choices=list(PRIORS))
    parser.add_argument("n", type=int)
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument(
        "--how",
        choices=["solver", "unrolled", "steps", "kept", "again"],
        default="solver",
    )
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    A, b = problem(args.n, args.coils, args.device)
    prior, iters = PRIORS[args.prior](args.device), args.iters
    if args.how == "solver":
        if args.solver == "admm":
            how = {"rho": 0.1, "iters": iters, "cg_iters": 5}
        else:
            how = {"step": 0.9, "iters": iters}

        def solve():
            return getattr(mr, args.solver)(A.N, b, prior, **how)

    else:
        if args.solver == "admm":
            block = mr.ADMMBlock(prior, rho=0.1, cg_iters=5)
        else:
            block = mr.FISTABlock(prior, step=0.9)
        net = mr.Unrolled(block, iters)
        if args.how == "steps":
            net._whole = lambda *_: None
        elif args.how in ("kept", "again"):
            keeps = net._keeps
            net._keeps = lambda *how: keeps(*how) is None or args.how == "kept"
        net.requires_grad_(args.train)

        def solve():
            x = net(A.N, b)
            if args.train:
                net.zero_grad()
                x.abs().square().sum().backward()
            return x.detach()

    with torch.set_grad_enabled(args.train):
        solve()
        peak, best = Peak(args.device), float("inf")
        for _ in range(3):
            peak.start()
            start = time.perf_counter()
            x = solve()
            if args.device != "cpu":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
            most, size = peak.most(), float(torch.linalg.vector_norm(x))
            del x
    case = f"{args.solver} {args.prior} {args.n} {args.how}{' train' * args.train}"
    print(
        f"{case}: {best * 1e3 / iters:.1f} ms an iteration, {most:.0f} MiB, "
        f"|x| {size:.5e}"
    )


if __name__ == "__main__":
    main()
