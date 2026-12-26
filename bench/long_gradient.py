"""Time and memory of the implicit gradient of 40 steps with a wavelet or blocks, whose
shifts are drawn, on one volume.

    python bench/long_gradient.py [side] [device] [steps]
"""

import resource
import sys
import time

import mrlang as mr
import torch


def main():
    n, device, steps = [*sys.argv[1:], *["192", "cuda", "40"][len(sys.argv) - 1 :]]
    n, steps, card = int(n), int(steps), device == "cuda"
    shape = (n, n, n) if card else (1, n, n)
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(8, *shape, dtype=torch.complex64, generator=g).to(device)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(shape[-2:], generator=g) < 0.4).to(device)
    A = mr.Sense(maps, mask=mask)
    b = A.N(torch.randn(shape, dtype=torch.complex64, generator=g).to(device))
    axes = (-3, -2, -1) if card else (-2, -1)
    priors = {
        "wavelet": lambda: mr.priors.Wavelet(axes, 0.01),
        "blocks": lambda: mr.priors.LocallySparse(axes, 0.01, block=4),
    }

    def now():
        if card:
            torch.cuda.synchronize()
        return time.perf_counter()

    for name, prior in priors.items():
        for solver in ("fista", "admm"):
            for _ in range(2):  # the second is the one that counts
                given = b.clone().requires_grad_()
                if card:
                    torch.cuda.reset_peak_memory_stats()
                t = now()
                if solver == "fista":
                    x = mr.fista(A.N, given, prior(), step=0.9, iters=steps)
                else:
                    x = mr.admm(A.N, given, prior(), rho=0.2, iters=steps, cg_iters=4)
                there = now()
                x.abs().square().sum().backward()
                back = now()
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10
            if card:
                peak = torch.cuda.max_memory_allocated() >> 20
            print(
                f"{name} {solver} {steps} steps, {tuple(shape)}: solve "
                f"{1e3 * (there - t):.0f} ms, gradient {1e3 * (back - there):.0f} ms, "
                f"{peak} MiB at most, |g| {float(given.grad.norm()):.4g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
