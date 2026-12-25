"""Whole reconstructions with a pose per shot, beside the same without motion.

    python src/tests/bench_motion_solves.py [--device cuda] [--part 2] [--only admm-tv]

The volume and shots of bench_motion.py, three fifths of the lines at random.  A
row is a solver with a prior, or an unrolled network and its gradient; ``still`` has
no motion, ``posed`` has poses that are known, ``learned`` the gradient by them as
well.  A line has the time and the memory added at the peak, each case in a process
of its own.
"""

import argparse
import json
import subprocess
import sys

import torch
from bench_joint import once, problem

SOLVERS = ("cg", "fista-l1", "fista-wavelet", "fista-llr", "admm-tv", "admm-llr")
UNROLLED = ("ist-l1", "admm-tv", "admm-network")


class Small(torch.nn.Module):
    """Three convolutions of a volume; what a network costs is not the point."""

    def __init__(self) -> None:
        super().__init__()
        sizes = (2, 8, 8, 2)
        pairs = zip(sizes, sizes[1:], strict=False)
        self.layers = torch.nn.ModuleList(
            torch.nn.Conv3d(a, b, 3, padding=1) for a, b in pairs
        )

    def forward(self, x, sigma):
        y = x
        for layer in self.layers[:-1]:
            y = torch.relu(layer(y))
        return x - self.layers[-1](y)


def radial(shape, shots, spokes=8192):
    """Spokes through the centre in all directions, dealt out to the shots."""
    g = torch.Generator().manual_seed(0)
    towards = torch.randn(spokes // shots * shots, 3, generator=g)
    towards /= towards.norm(dim=-1, keepdim=True)
    along = torch.arange(shape[-1]) / shape[-1] - 0.5
    k = towards[:, None] * along[:, None] * torch.tensor(shape[::-1])
    return k.reshape(shots, spokes // shots, shape[-1], 3)


def prior(name, scale):
    import mrlang as mr

    P, axes = mr.priors, (0, 1, 2)
    if name == "network":
        torch.manual_seed(0)
        return P.ImplicitPrior(mr.Denoiser(Small()), sigma=0.05)
    return {
        "l1": lambda: P.L1(1e-3 * scale),
        "tv": lambda: P.TotalVariation(axes, 1e-3 * scale),
        "wavelet": lambda: P.Wavelet(axes, 1e-3 * scale),
        "llr": lambda: P.LocallyLowRank((1, 2), 1e-2 * scale, (0,)),
    }[name]()


def one(args):
    import mrlang as mr

    kind, _, name = args.only.removeprefix("unrolled-").partition("-")
    maps, image, masks, voxel, turns, shifts = problem(args)
    maps, image = maps.to(args.device), image.to(args.device)
    lines = {"masks": masks}
    if args.radial:
        lines = {"traj": radial(image.shape, args.radial), "coil_frame": args.frame}
        times = args.radial // 3 + 1
        turns = turns.repeat(times, 1, 1)[: args.radial]
        shifts = shifts.repeat(times, 1)[: args.radial]
    E = mr.ShotSense(maps, voxel_size=voxel, **lines)
    A = E.posed() if args.way == "still" else E.posed(turns, shifts)
    b, N = A.H(A(image)), A.N
    of = prior(name, float(b.abs().max())) if name else None

    def solve(iters):
        if kind == "cg":
            return mr.cg(N, b, iters=iters)
        if kind == "fista":
            return mr.fista(N, b, of, step=0.9, iters=iters)
        return mr.admm(N, b, of, iters=iters, cg_iters=5)

    def train(iters):
        block = mr.ISTBlock(of, step=0.9)
        if kind == "admm":
            block = mr.ADMMBlock(of, cg_iters=5)
        normal, leaves = N, [b.clone().requires_grad_()]
        if args.way == "learned":
            poses = [t.clone().requires_grad_() for t in (turns, shifts)]
            normal, leaves = E.posed(*poses).N, leaves + poses
        x = mr.Unrolled(block, iters)(normal, leaves[0])
        return torch.autograd.grad(x.abs().square().sum(), leaves)

    run = train if args.only.startswith("unrolled-") else solve
    run(1)
    N(b)
    out = {"case": args.only, "way": args.way}
    out["normal s"] = min(once(lambda: N(b), args.device)["s"] for _ in range(3))
    print(json.dumps(out | once(lambda: run(args.iters), args.device)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--way", choices=("still", "posed", "learned"))
    parser.add_argument("--only")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--part", type=int, default=1, help="divides every size")
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--radial", type=int, help="so many shots of spokes instead")
    parser.add_argument("--frame", default="scanner", choices=("scanner", "object"))
    args = parser.parse_args()
    args.random = True
    if args.way:
        one(args)
        return
    cases = [*SOLVERS, *(f"unrolled-{c}" for c in UNROLLED)]
    for case in [args.only] if args.only else cases:
        ways = ("still", "posed", "learned")
        for way in ways if case.startswith("unrolled") else ways[:2]:
            more = ["--only", case, "--way", way]
            subprocess.run([sys.executable, *sys.argv, *more], check=False)


if __name__ == "__main__":
    main()
