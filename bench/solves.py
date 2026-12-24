"""Whole solves: the time of an iteration and the memory of the run.

    python bench/solves.py tv 192 8        # ADMM, total variation, 8 coils
    python bench/solves.py wavelet 256 4   # FISTA
    python bench/solves.py l1 256 4        # ADMM, an L1 norm of the image

One case per process.  The memory is what the solve adds at its peak to what
the process or the card held before, in images; plans are made inside it.
"""

import argparse
import math
import time

import mrlang as mr
import torch


def problem(n, coils, device, rank=3):
    """Every second line of a cube, or of a square with ``rank`` 2."""
    shape = (n,) * rank
    torch.manual_seed(1)
    axes = [torch.linspace(-1, 1, n) for _ in range(rank)]
    r2 = sum(a.square() for a in torch.meshgrid(*axes, indexing="ij"))
    image = (r2 < 0.7).to(torch.complex64) + 0.5 * (r2 < 0.2)
    phase = [1 + 0.3 * torch.cos(axes[0] * (c + 1)) for c in range(coils)]
    maps = torch.stack(
        [p.reshape(-1, *(1,) * (rank - 1)) * torch.ones(shape) for p in phase]
    )
    maps = (maps / math.sqrt(coils)).to(torch.complex64)
    mask = (torch.rand(shape[-2:]) < 0.5).float().expand(shape).contiguous()
    A = mr.Sense(maps.to(device), mask=mask.to(device))
    return A, A.H(A(image.to(device)))


CASES = {
    "tv": lambda A, b, n: mr.admm(
        A.N, b, mr.priors.TotalVariation(tuple(range(b.dim())), 1e-3), iters=n
    ),
    "tgv": lambda A, b, n: mr.admm(
        A.N,
        b,
        mr.priors.TotalGeneralizedVariation(tuple(range(b.dim())), 1e-3),
        iters=n,
    ),
    "l1": lambda A, b, n: mr.admm(A.N, b, mr.priors.L1(1e-3), iters=n),
    "wavelet": lambda A, b, n: mr.fista(
        A.N, b, mr.priors.Wavelet(tuple(range(b.dim())), 1e-3), step=0.5, iters=n
    ),
}


class Peak:
    """The most memory held inside the block, beyond that at its start."""

    def __init__(self, device):
        self.card = device.startswith("cuda")

    def _resident(self, name):
        with open("/proc/self/status") as f:
            return next(int(v.split()[1]) << 10 for v in f if v.startswith(name))

    def __enter__(self):
        if self.card:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            self.start = torch.cuda.memory_allocated()
        else:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            self.start = self._resident("VmRSS")
        return self

    def __exit__(self, *_):
        if self.card:
            torch.cuda.synchronize()
            self.bytes = torch.cuda.max_memory_allocated() - self.start
        else:
            self.bytes = self._resident("VmHWM") - self.start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=CASES)
    p.add_argument("n", type=int)
    p.add_argument("coils", type=int)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--rank", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save", help="write the image here")
    a = p.parse_args()
    with torch.no_grad():
        A, b = problem(a.n, a.coils, a.device, a.rank)
        run = CASES[a.case]
        with Peak(a.device) as peak:
            run(A, b, 3)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            x = run(A, b, a.iters)
            if a.device != "cpu":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) / a.iters)
    image = b.numel() * b.element_size()
    print(
        f"{a.case} {'x'.join(map(str, b.shape))}, {a.coils} coils: "
        f"{1e3 * min(times):.1f} ms an iteration (worst run {1e3 * max(times):.1f}), "
        f"{peak.bytes / image:.1f} images beside the data ({peak.bytes >> 20} MiB)"
    )
    if a.save:
        torch.save(x.cpu(), a.save)


if __name__ == "__main__":
    main()
