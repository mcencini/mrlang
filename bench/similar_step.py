"""The steps on groups of similar patches, the places known: time in ms of a
step, of its derivative and of the adjoint, and the peak beside the image in MiB.

python bench/similar_step.py [--size 192] [--device cuda] [--runs 3]
"""

import argparse
import statistics
import time

import torch

from mrlang import _similar

CASES = [  # contrasts, patches, side, step, what is lowered
    (5, 10, 5, 3, (0.1, 0.1)),
    (5, 10, 5, 3, (0.0, 0.1)),
    (5, 10, 5, 3, (0.1, 0.0)),
    (5, 8, 4, 4, (0.1, 0.1)),
    (10, 20, 5, 4, (0.1, 0.1)),
    (2, 6, 3, 2, (0.1, 0.1)),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--runs", type=int, default=3)
    a = p.parse_args()
    cuda = a.device.startswith("cuda")
    gen = torch.Generator(device=a.device).manual_seed(0)
    for joint, K, side, step, t in CASES:
        shape = (joint, a.size, a.size, a.size)
        search = _similar.Search(shape, (1, 2, 3), (0,), (side,) * 3, (2,) * 3, step, K)
        x = torch.randn(shape, dtype=torch.complex64, device=a.device, generator=gen)
        places = [search.places(x.device)]
        counts = [torch.empty(search.n, device=a.device)]
        search.run(x.clone(), (0.1, 0.1), places=places, counts=counts)
        found = dict(places=places, known=True)
        ways = dict(
            step=lambda y: search.run(y, t, **found),  # noqa: B023
            derivative=lambda y: search.run(x, t, along=y, **found),  # noqa: B023
            adjoint=lambda y: search.run(  # noqa: B023
                x, t, along=y, back=True, counts=counts, **found  # noqa: B023
            ),
        )
        line = []
        for name, way in ways.items():
            times, y, peak = [], x.clone(), 0.0
            for _ in range(a.runs + 1):
                y.copy_(x)
                if cuda:
                    torch.cuda.synchronize(x.device)
                    torch.cuda.reset_peak_memory_stats(x.device)
                    held = torch.cuda.memory_allocated(x.device)
                start = time.perf_counter()
                way(y)
                if cuda:
                    torch.cuda.synchronize(x.device)
                    high = torch.cuda.max_memory_allocated(x.device)
                    peak = max(peak, (high - held) / 2**20)
                times.append(1e3 * (time.perf_counter() - start))
            beside = f" {peak:.0f} MiB" if cuda else ""
            line.append(f"{name} {statistics.median(times[1:]):.1f} ms{beside}")
        case = f"{joint} x {a.size}^3, {K} patches of {side}, {t}:"
        print(case, ", ".join(line), flush=True)


if __name__ == "__main__":
    main()
