"""One fixed development workload per process for #151. No schedule search data."""

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import torch

import mrlang as mr
from mrlang.uncertainty import Noisy, covariance


def workload(case, shape, device):
    g = torch.Generator().manual_seed(151)

    def sample(*size):
        return torch.randn(*size, generator=g, dtype=torch.complex64).to(device)

    if case == "variance":
        noise = Noisy(sample(*shape).real.contiguous())

        def variance():
            return covariance(
                lambda x: 0.125 * x,
                noise,
                space=len(shape),
                method="gradients",
                check=False,
            ).variance(0)

        return variance, lambda y: torch.testing.assert_close(
            y, torch.full_like(y, 1 / 64)
        )

    maps = sample(4, *shape)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(*shape[:-1], 1, generator=g) < 0.4).expand(shape)
    op = mr.Sense(maps, mask=mask.float().to(device))
    data = sample(*op.oshape)
    if case in ("cg", "lsmr", "lsqr", "auto"):

        def solve():
            result = mr.least_squares(
                op, data, method=case, damp=0.5, iters=100, check=1, tol=1e-5
            )
            if not result.converged:
                raise RuntimeError(result.reason)
            return result.x

        def check(y):
            # External residual using only forward and adjoint actions.
            error = op.H(op(y) - data) + 0.25 * y
            if not error.norm() <= 2e-5 * op.H(data).norm():
                raise RuntimeError("normal residual exceeds tolerance")

        return solve, check

    b = sample(*shape)
    axes = tuple(range(-len(shape), 0))
    prior = (
        mr.priors.TotalGeneralizedVariation
        if "tgv" in case
        else mr.priors.TotalVariation
    )(axes, 0.01)

    def run():
        if case.startswith("admm"):
            return mr.admm(op.N, b, prior, iters=5, cg_iters=4, cg_tol=0.0)
        x = b.detach().requires_grad_(case.startswith("grad"))
        if case == "fista":
            return mr.fista(op.N, x, mr.priors.Box(-0.2, 0.4), step=0.9, iters=8)
        out = mr.pridu(op.N, x, prior, step=0.9, iters=8)
        if x.requires_grad:
            return torch.autograd.grad(out.abs().square().sum(), x)[0]
        return out

    return run, lambda _: None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=[
            "cg",
            "lsmr",
            "lsqr",
            "auto",
            "variance",
            "fista",
            "admm-tv",
            "admm-tgv",
            "pridu-tv",
            "pridu-tgv",
            "grad-tv",
            "grad-tgv",
        ],
    )
    parser.add_argument("shape", help="e.g. 64x96x128")
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--budget")
    parser.add_argument("--repeat", type=int, default=5)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path)
    files.add_argument("--compare", type=Path)
    args = parser.parse_args()
    shape = tuple(map(int, args.shape.split("x")))
    if len(shape) not in (2, 3) or min(shape) < 1 or args.repeat < 1:
        parser.error("use a positive plane or volume and at least one warm repeat")
    card = args.device == "cuda"
    timings, peaks, reserved = [], [], []
    with mr.memory(budget=args.budget):
        run, check = workload(args.case, shape, args.device)
        for i in range(args.repeat + 1):
            if card:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            out = run()
            if card:
                torch.cuda.synchronize()
            timings.append(1000 * (time.perf_counter() - start))
            if card:
                peaks.append(torch.cuda.max_memory_allocated() - before)
                reserved.append(torch.cuda.max_memory_reserved())
            if i < args.repeat:
                del out
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        check(out)
    out = out.detach().cpu()
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite result")
    if args.save:
        with args.save.open("xb") as target:
            torch.save(out, target)
    if args.compare:
        ref = torch.load(args.compare, map_location="cpu", weights_only=True)
        torch.testing.assert_close(out, ref, rtol=2e-4, atol=2e-5)
    print(
        json.dumps(
            dict(
                case=args.case,
                shape=shape,
                device=args.device,
                budget=args.budget,
                first_ms=timings[0],
                median_ms=statistics.median(timings[1:]),
                times_ms=timings,
                added_peak_bytes=peaks,
                reserved_peak_bytes=reserved,
                linux_peak_rss_kib=rss,
                compared=bool(args.compare),
            )
        )
    )


if __name__ == "__main__":
    main()
