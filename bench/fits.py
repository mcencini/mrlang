"""A fit of R2*, field and water from echoes with a pattern each, the readout sampled in
full: time, peak memory, misfit, error, of the whole volume and a few places at a time.

    python bench/fits.py cuda 32 192 192 --echoes 8 --coils 8 [--budget 8G]"""

import argparse
import os
import statistics
import time

import mrlang as mr
import torch
from by_kernel import recorded
from by_kernel import report as report_kernels
from solves import Peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("shape", type=int, nargs=3)
    parser.add_argument("--echoes", type=int, default=8)
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--cg", type=int, default=10)
    parser.add_argument("--axis", type=int, default=0, help="the readout")
    parser.add_argument("--prior", type=float, help="weight of wavelets in the plane")
    parser.add_argument("--points", action="store_true", help="no lines: no places")
    parser.add_argument("--equation", action="store_true", help="written in PyTorch")
    parser.add_argument("--budget")
    parser.add_argument("--places", nargs="+", default=["0", ""])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--kernels", action="store_true", help="what a card ran")
    args = parser.parse_args()
    g, shape = torch.Generator().manual_seed(0), tuple(args.shape)

    def rand(*size):
        return torch.rand(size, generator=g)

    maps = torch.randn(args.coils, *shape, dtype=torch.complex64, generator=g)
    size = [args.echoes, *shape]
    if not args.points:
        size[1 + args.axis] = 1
    times = torch.linspace(0.004, 0.05, args.echoes)
    model = mr.MultiEcho(times, shape, scale={"R2": 50.0, "field": 50.0})
    x = model.initial(R2=10 + 30 * rand(*shape), field=16 * rand(*shape) - 8, water=1.0)
    x[2] *= 0.8 + 0.4 * rand(*shape)
    start = model.initial(R2=25.0, water=1.0)
    if args.equation:  # two real unknowns, and a map that it closes over
        gain = (0.8 + 0.4 * rand(*shape, 1)).to(args.device)
        rates = 20 * times.to(args.device)

        def decay(p):
            return p[..., :1] * gain * torch.exp(-rates * p[..., 1:])

        model = mr.SignalModel(decay)
        x = torch.stack([0.8 + 0.4 * rand(*shape), 0.5 + rand(*shape)], -1)
        start = torch.ones_like(x)
    E = mr.Sense(
        maps.to(args.device) / args.coils**0.5,
        mask=(rand(*size) < 0.6).float().to(args.device),
        image_shape=(args.echoes, *shape),
    )
    x, start = x.to(args.device), start.to(args.device)
    with torch.no_grad():
        F = E @ model
        y = F(x)

        def solve():
            how = {"iters": args.steps, "cg_iters": args.cg}
            if args.prior:
                axes = tuple(a - 3 for a in range(3) if a != args.axis)
                if args.equation:
                    axes = tuple(a - 1 for a in axes)
                joint = -1 if args.equation else 0
                wavelets = mr.priors.Wavelet(axes, args.prior, joint_axes=(joint,))
                how |= {"prior": wavelets, "alpha_min": 0.05}
            made = mr.irgnm(F, y, start, **how)
            if made.is_cuda:
                torch.cuda.synchronize()
            return made

        def report(places):
            solve()
            with Peak(args.device) as peak:
                made = solve()
            took = []
            for _ in range(args.repeats):
                begin = time.perf_counter()
                solve()
                took.append(time.perf_counter() - begin)
            misfit = float((F(made) - y).norm() / y.norm())
            print(
                f"{shape}, {args.echoes} echoes, places {places or 'by the rule'}: "
                f"{statistics.median(took) * 1e3:.0f} ms, peak {peak.bytes >> 20} MiB, "
                f"misfit {misfit:.2e}, off {float((made - x).norm() / x.norm()):.2e}",
                flush=True,
            )
            if args.kernels:
                report_kernels("the fit", recorded(solve), first=25)

        for places in args.places:
            os.environ["MRLANG_PLACES"] = places
            if args.budget:
                with mr.memory(budget=args.budget):
                    report(places)
            else:
                report(places)


if __name__ == "__main__":
    main()
