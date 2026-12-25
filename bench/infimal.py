"""A dynamic series with total variation, total generalized variation and the
infimal convolution of either, by ``mr.admm`` and by BART's ``pics``.

    python bench/infimal.py mrlang|bart tv|tgv|ictv|ictgv [device] [frames] [n] [iters]

One case a process, as the memory is the peak of this one above what it held before
the solve: resident memory on the CPU, PyTorch's on a card.  ``iters`` counts linear
steps, ten to an iteration of ADMM.  ``--save`` keeps the image, ``--against`` prints
the distance to one.
"""

import argparse
import math
import re
import time
from pathlib import Path

import mrlang as mr
import torch

P = mr.priors
SLOW, QUICK, WEIGHTS, RHO = (5.0, 1.0, 1.0), (0.5, 1.0, 1.0), (0.002, 0.004), 0.05
S = (-2, -1)


def series(frames: int, n: int, coils: int):
    """A disc that beats in a still one, its coil maps, and a mask per frame."""
    g = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij")
    still = ((x**2 + y**2) < 0.6).float() * (1 + 0.2 * y)
    beat = 0.25 + 0.08 * torch.sin(2 * math.pi * torch.arange(frames) / frames)
    beating = ((x - 0.1) ** 2 + (y + 0.2) ** 2).sqrt() < beat[:, None, None]
    image = (still + 0.7 * beating).to(torch.complex64)
    angle = 2 * math.pi * torch.arange(coils)[:, None, None] / coils
    near = torch.exp(-((x - angle.cos()) ** 2) - (y - angle.sin()) ** 2)
    maps = torch.polar(near, angle * x)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = (torch.rand((frames, n, 1), generator=g) < 0.25).float()
    mask[:, n // 2 - 6 : n // 2 + 6] = 1
    return image, maps, mask.expand(frames, n, n).contiguous(), g


def prior(kind: str):
    make = P.TotalGeneralizedVariation if "tgv" in kind else P.TotalVariation
    a = make((0, 1, 2), WEIGHTS[0], scales=SLOW)
    if not kind.startswith("ic"):
        return a
    return P.InfimalConvolution(a, make((0, 1, 2), WEIGHTS[1], scales=QUICK))


def resident(what: str) -> float:
    text = Path("/proc/self/status").read_text()
    return int(re.search(rf"{what}:\s+(\d+)", text)[1]) / 1024


def measured(run, device: str):
    if device == "cpu":
        Path("/proc/self/clear_refs").write_text("5")
        held = resident("VmRSS")
    else:
        torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated() / 2**20
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = run()
    if device != "cpu":
        torch.cuda.synchronize()
    t = time.perf_counter() - t
    peak = resident("VmHWM") if device == "cpu" else None
    peak = torch.cuda.max_memory_allocated() / 2**20 if peak is None else peak
    return out, t, peak - held


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("by", choices=("mrlang", "bart"))
    a.add_argument("kind", choices=("tv", "tgv", "ictv", "ictgv"))
    a.add_argument("device", nargs="?", default="cpu")
    a.add_argument("frames", nargs="?", type=int, default=16)
    a.add_argument("n", nargs="?", type=int, default=128)
    a.add_argument("iters", nargs="?", type=int, default=300)
    a.add_argument("--coils", type=int, default=8)
    a.add_argument("--rho", type=float, default=RHO)
    a.add_argument("--save")
    a.add_argument("--against")
    a = a.parse_args()
    x, maps, mask, g = series(a.frames, a.n, a.coils)
    maps, mask = maps.to(a.device), mask.to(a.device)
    E = mr.FFT((a.coils, a.frames, a.n, a.n), axes=S, centred=True)
    A = mr.Diagonal(mask, E.oshape) @ E @ mr.Coils(maps[:, None], x.shape)
    y = A(x.to(a.device))
    y = y + mask * 0.02 * torch.randn(y.shape, dtype=y.dtype, generator=g).to(y)
    if a.by == "mrlang":
        b, reg = A.H(y), prior(a.kind)

        def run():
            with torch.no_grad():
                return mr.admm(A.N, b, reg, iters=a.iters // 10, cg_iters=10, rho=a.rho)

    else:
        from bartorch import _reference
        from bartorch import priors as ref

        name = "InfimalConvolution" * a.kind.startswith("ic")
        name += "TGV" if a.kind == "ictgv" else "TV" if a.kind == "ictv" else ""
        name = (
            name or {"tv": "TotalVariation", "tgv": "TotalGeneralizedVariation"}[a.kind]
        )
        more = {"gamma": (1.0, WEIGHTS[1] / WEIGHTS[0])} if a.kind[:2] == "ic" else {}
        scales = {"tvscales": SLOW[::-1]}
        scales |= {"tvscales2": QUICK[::-1]} if a.kind[:2] == "ic" else {}
        N, T = a.n, a.frames
        k = y.transpose(0, 1).reshape(T, 1, a.coils, 1, N, N)

        def run():
            return _reference.pics(
                k,
                maps.view(1, 1, a.coils, 1, N, N),
                pattern=mask.view(T, 1, 1, 1, N, N),
                regularizers=getattr(ref, name)((0, 4, 5), WEIGHTS[0], **more),
                **dict(solver="admm", maxiter=a.iters, admm_rho=a.rho, cg_maxiter=10),
                **dict(data_scaling=1.0, **scales),
            ).reshape(T, N, N)

    out, t, peak = measured(run, a.device)
    text = (
        f"{a.by:6s} {a.kind:5s} {a.frames} x {a.n}^2, {a.coils} coils, {a.iters} steps:"
    )
    text += f" {t:7.2f} s, {1e3 * t / a.iters:6.1f} ms a step, {peak:6.0f} MiB"
    if a.save:
        torch.save(out.cpu(), a.save)
    if a.against:
        want = torch.load(a.against)
        text += f", {100 * float((out.cpu() - want).norm() / want.norm()):.3f} % away"
    print(text, flush=True)


if __name__ == "__main__":
    main()
