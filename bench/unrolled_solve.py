"""Two ADMM steps of an unrolled network, 10 conjugate gradient steps each: the
solves on the whole volume (``--places 0``) or a few places at a time
(runtime/parts.h), whatever the prior looks along.

    python bench/unrolled_solve.py 160 [--device cuda] [--prior tv] [--places N]

One variant a process, so that the peaks are its own.
"""

import argparse
import os
import time

import torch
from stack import Peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--coils", type=int, default=6)
    p.add_argument("--prior", choices=("network", "tv"), default="network")
    p.add_argument("--places")
    p.add_argument("--repeats", type=int, default=4)
    a = p.parse_args()
    if a.places is not None:
        os.environ["MRLANG_PLACES"] = a.places
    import mrlang as mr
    from mrlang import priors

    n, g = a.n, torch.Generator().manual_seed(0)
    maps = torch.randn(a.coils, n, n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(1, n, n, generator=g) < 0.3).float()
    E = mr.Sense(maps.to(a.device) / a.coils**0.5, mask=mask.to(a.device))
    b = torch.randn(n, n, n, dtype=torch.complex64, generator=g).to(a.device)
    b = E.N(b)
    gain = torch.tensor(0.9, requires_grad=True, device=a.device)
    if a.prior == "tv":
        prior = priors.TotalVariation((0, 1, 2), 0.02)
    else:
        prior = priors.ImplicitPrior(lambda v, sigma: gain * v, 0.1)
    block = mr.ADMMBlock(prior, rho=0.3, cg_iters=10, cg_tol=0.0)
    block.rho.requires_grad_()
    net, peak = mr.Unrolled(block, 2), Peak(a.device)

    def run(back):
        with torch.set_grad_enabled(back):
            out = net(E.N, b)
            if back:
                out.abs().sum().backward()
        if a.device != "cpu":
            torch.cuda.synchronize()

    for back in (False, True):
        run(back)
        peak.start()
        times = []
        for _ in range(a.repeats):
            start = time.perf_counter()
            run(back)
            times.append(time.perf_counter() - start)
        what = "with the gradient" if back else "forward"
        ms = 1e3 * min(times)
        print(
            f"{a.prior} {n} places={a.places}: {what} {ms:.0f} ms, {peak.most():.0f} MiB"
        )


if __name__ == "__main__":
    main()
