"""The primal-dual algorithm on a volume: time of an iteration, peak memory, image.

    python bench/primal_dual.py cuda 192 256 --prior wavelet tv

``MRLANG_PLACES=0`` keeps the image whole; ``--save`` writes the images down, and
``--against`` compares with those of another run."""

import argparse
import statistics
import time

import mrlang as mr
import torch
from solves import Peak

PRIORS = {
    "wavelet": lambda: mr.priors.Wavelet((-2, -1), 1e-3),
    "tv": lambda: mr.priors.TotalVariation((-2, -1), 1e-3),
    "tv, volume": lambda: mr.priors.TotalVariation((-3, -2, -1), 1e-3),
    "tgv": lambda: mr.priors.TotalGeneralizedVariation((-2, -1), 1e-3),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--prior", nargs="+", default=list(PRIORS), choices=PRIORS)
    parser.add_argument("--save")
    parser.add_argument("--against")
    args = parser.parse_args()
    card = args.device.startswith("cuda")
    before, images = torch.load(args.against) if args.against else {}, {}
    for n in args.sizes:
        g = torch.Generator().manual_seed(n)

        def noise(*shape, g=g):
            return torch.randn(shape, dtype=torch.complex64, generator=g)

        maps = (noise(args.coils, n, n, n) / args.coils**0.5).to(args.device)
        mask = (torch.rand(1, n, n, generator=g) < 0.4).float().to(args.device)
        A = mr.Sense(maps, mask=mask)
        b = A.N(noise(n, n, n).to(args.device))
        for name in args.prior:
            prior = PRIORS[name]()

            def solve(iters, prior=prior, normal=A.N, b=b):
                begin = time.perf_counter()
                x = mr.pridu(normal, b, prior, iters=iters)
                if card:
                    torch.cuda.synchronize()
                return x, time.perf_counter() - begin

            with torch.no_grad():
                solve(4), solve(args.iters)
                times = []
                for _ in range(5):
                    start, end = solve(4)[1], solve(args.iters)[1]
                    times.append((end - start) / (args.iters - 4))
                with Peak(args.device) as peak:
                    x = solve(args.iters)[0]
            images[n, name] = x = x.cpu()
            line = f"{n}^3 {name}: {statistics.median(times) * 1e3:.2f} ms an iteration"
            line += f", peak {peak.bytes >> 20} MiB"
            if (n, name) in before:
                other = before[n, name]
                line += f", differs by {float((x - other).norm() / other.norm()):.1e}"
            print(line, flush=True)
    if args.save:
        torch.save(images, args.save)


if __name__ == "__main__":
    main()
