"""Whole solves: the time of an iteration and the memory of the run.

    python bench/solves.py tv 192 8        # ADMM, total variation, 8 coils
    python bench/solves.py wavelet 256 4   # FISTA
    python bench/solves.py l1 256 4        # ADMM, an L1 norm of the image
    python bench/solves.py planes 256 8    # FISTA, wavelets across the readout
    python bench/solves.py cg 256 8 --contrasts 4 --device cuda --places 1

One case per process.  The memory is what the solve adds at its peak to what
the process or the card held before, in images; plans are made inside it.
"""

import argparse
import math
import os
import time

import mrlang as mr
import torch


def problem(n, coils, device, rank=3, contrasts=0, host=False):
    """Every second line of a cube, or of a square with ``rank`` 2; with
    ``contrasts`` so many coefficients from 16 frames, each with a third of the
    lines.  ``host``: maps and data stay in host memory."""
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
    at = "cpu" if host else device
    if contrasts:
        basis = torch.linalg.qr(torch.randn(16, contrasts))[0].T.contiguous()
        mask = (torch.rand(16, 1, *shape[-2:]) < 0.35).float()
        A = mr.Sense(maps.to(at), mask=mask.to(at), basis=basis.to(at))
        image = image * torch.randn(contrasts, *(1,) * rank)
        return A, A.N(image.to(at))
    mask = (torch.rand(shape[-2:]) < 0.5).float().expand(shape).contiguous()
    A = mr.Sense(maps.to(at), mask=mask.to(at))
    return A, A.H(A(image.to(at)))


#: Where conjugate gradients run, if not where the data are.
WHERE = None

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
    # What leaves the places along the readout apart (mrlang/_places.py).
    "planes": lambda A, b, n: mr.fista(
        A.N, b, mr.priors.Wavelet((-2, -1), 1e-3), step=0.5, iters=n
    ),
    "tvplanes": lambda A, b, n: mr.admm(
        A.N, b, mr.priors.TotalVariation((-2, -1), 1e-3), iters=n
    ),
    "cg": lambda A, b, n: mr.cg(A.N, b, iters=n, tol=0, device=WHERE),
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
    global WHERE
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=CASES)
    p.add_argument("n", type=int)
    p.add_argument("coils", type=int)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--rank", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--contrasts", type=int, default=0)
    p.add_argument("--places", help="MRLANG_PLACES for this run")
    p.add_argument("--host", action="store_true", help="maps and data in host memory")
    p.add_argument("--budget", help="memory the card may use")
    p.add_argument("--save", help="write the image here")
    a = p.parse_args()
    if a.places is not None:
        os.environ["MRLANG_PLACES"] = a.places
    WHERE = a.device if a.host else None
    given = {"budget": a.budget, "device": a.device if a.host else None}
    with torch.no_grad(), mr.memory(**given):
        A, b = problem(a.n, a.coils, a.device, a.rank, a.contrasts, a.host)
        run = CASES[a.case]
        with Peak(a.device) as peak:
            run(A, b, a.iters)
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
