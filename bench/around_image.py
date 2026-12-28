"""What stands around the kernel of a solve, one way against the other in one process:
a phase of the image, shots with a phase each, real images, segments of a field map
beside a radial encoding, and the start of a short solve.

    python bench/around_image.py [--device cuda] [--small] [--only shots ...]

A line a case and way: ms an iteration, the peak beside the data in MiB, and how far the
image is from that of the first way after ten times as many iterations: in conjugate
gradients places have step sizes of their own, another path to the same image.
``places``: a few places at a time, with the phase in their maps (MRLANG_PLACES=1);
``whole``: a pass over the image on either side; ``default``: the one of them that the
planner takes.
"""

import argparse
import math
import os
import statistics
import time

import mrlang as mr
import torch
from solves import Peak

SHAPES = [(96, 128, 128), (32, 192, 192), (192, 192, 192), (256, 256, 256)]


def smooth(shape, seed, turns=1.0):
    """A phase that varies slowly over the image."""
    g = torch.Generator().manual_seed(seed)
    axes = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    a = torch.rand(len(shape), generator=g) * 2 - 1
    angle = sum(c * (x + 0.5 * x.square()) for c, x in zip(a, axes, strict=True))
    return torch.polar(torch.ones(shape), math.pi * turns * angle)


def scene(shape, coils):
    axes = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    r2 = sum(x.square() for x in axes)
    image = ((r2 < 0.7) + 0.5 * (r2 < 0.2)).to(torch.complex64)
    maps = torch.stack(
        [
            (1 + 0.3 * torch.cos(axes[0] * (c + 1))) * smooth(shape, c)
            for c in range(coils)
        ]
    )
    return image, maps / math.sqrt(coils)


def lines(shape, seed, share=0.4):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(shape[0], shape[1], 1, generator=g) < share).float()


def compare(name, ways, device, iters, runs=5):
    """``ways``: a name and a function of the iterations that gives an image."""
    first, times = None, {k: [] for k in ways}
    peaks, off = {}, {}
    for k, run in ways.items():
        run(iters)
        with Peak(device) as peak:
            x = run(iters)
        peaks[k] = peak.bytes >> 20
        x = run(10 * iters)
        first = x if first is None else first
        off[k] = float((x - first).norm() / first.norm())
    for _ in range(runs):  # in turn, so that a slower minute meets all of them
        for k, run in ways.items():
            if device != "cpu":
                torch.cuda.synchronize()
            start = time.perf_counter()
            run(iters)
            if device != "cpu":
                torch.cuda.synchronize()
            times[k].append(1e3 * (time.perf_counter() - start) / iters)
    for k, v in times.items():
        print(
            f"{name:34s} {k:9s} {statistics.median(v):8.2f} ms ({min(v):.2f} to "
            f"{max(v):.2f}) {peaks[k]:6d} MiB  off {off[k]:.1e}",
            flush=True,
        )


def placed(run, value):
    def one(iters):
        if value:
            os.environ["MRLANG_PLACES"] = value
        try:
            return run(iters)
        finally:
            os.environ.pop("MRLANG_PLACES", None)

    return one


WAYS = {"whole": "0", "places": "1", "default": None}


def around(kind, shape, coils, device, iters=10):
    image, maps = scene(shape, coils)
    mask, phase = lines(shape, 5), smooth(shape, 50)
    at = {"mask": mask.to(device)}
    if kind == "plain":
        A = mr.Sense(maps.to(device), **at)
    elif kind == "phase":
        A = mr.Sense(maps.to(device), **at) @ mr.Diagonal(phase.to(device), shape)
    elif kind == "real":
        A = mr.Sense(maps.to(device), phase=phase.to(device), **at)
    else:
        A = mr.stack(
            [
                mr.Sense(maps.to(device), mask=lines(shape, s, 0.2).to(device))
                @ mr.Diagonal(smooth(shape, 60 + s).to(device), shape)
                for s in range(4)
            ]
        )
    b = A.N(image.to(device))
    solvers = {
        "CG": lambda iters: mr.cg(A.N, b, lam=1e-3, iters=iters),
        "wavelets y x": lambda iters: mr.fista(
            A.N, b, mr.priors.Wavelet((-3, -2), 1e-3), step=0.5, iters=iters
        ),
    }
    if kind == "shots":  # a prior that looks along every axis: no places apart
        tv = mr.priors.TotalVariation((-3, -2, -1), 1e-3)
        solvers["TV of all axes"] = lambda iters: mr.admm(
            A.N, b, tv, rho=0.1, iters=iters, cg_iters=3
        )
    for solver, run in solvers.items():
        size = "x".join(map(str, shape))
        ways = {k: placed(run, v) for k, v in WAYS.items()}
        compare(f"{kind} {solver} {size} c{coils}", ways, device, iters)


def segments(shape, coils, spokes, count, device, iters=10):
    """Field map and radial spokes: a chain of NUFFTs a segment, or one operator."""
    image, maps = scene(shape, coils)
    d, read = len(shape), shape[-1]
    g = torch.Generator().manual_seed(0)
    way = torch.randn(spokes, d, generator=g)
    way = way / way.norm(dim=-1, keepdim=True)
    traj = way[:, None] * torch.linspace(-0.5, 0.5, read)[:, None] * read
    E = mr.Sense(maps.to(device), traj=traj.to(device), toeplitz=True)
    b = torch.stack(
        [
            torch.exp(-2j * math.pi * torch.linspace(0, 1, read) * s)
            for s in range(count)
        ]
    )[:, None].expand(count, spokes, read)
    b = b.contiguous() / count
    c = torch.stack([smooth(shape, 7, 0.4 * s) for s in range(count)])
    found = {}
    for form in ("chains", "basis"):
        try:
            A = mr.Segmented(E, b.to(device), c.to(device), form=form)
            y = A.N(image.to(device))
            top = 1 / float(y.norm() / image.norm())
            found[form] = lambda iters, A=A, y=y, top=top: mr.cg(
                A.N, y, lam=1e-2 / top, iters=iters
            )
        except torch.OutOfMemoryError as e:
            print(form, "does not fit:", str(e)[:80])
    size = "x".join(map(str, shape))
    compare(f"segments {size} c{coils} l{count} s{spokes}", found, device, iters)


def weighted(shape, coils, device, iters=10):
    """``A.H @ W @ A``: one weight in the kernel (``WeightsAround``), or three of them,
    as those stay that somebody writes into."""
    image, maps = scene(shape, coils)
    g = torch.Generator().manual_seed(0)
    A = mr.Sense(maps.to(device), mask=lines(shape, 5).to(device))
    b = A.N(image.to(device))
    ways = {}
    for way in ("apart", "one"):
        W = mr.Diagonal(0.5 + torch.rand(shape, generator=g).to(device), A.oshape)
        W._rewritten = way == "apart"
        N = A.H @ W @ A
        ways[way] = lambda iters, N=N: mr.cg(N, b, lam=1e-2, iters=iters)
        g.manual_seed(0)
    size = "x".join(map(str, shape))
    compare(f"weights CG {size} c{coils}", ways, device, iters)


def thin(device):
    """Few places along the first axis, all along the readout.  Compare with
    MRLANG_PLANES=0: passes in place of planes in a card's cache."""
    for shape in ((40, 256, 256), (56, 256, 256), (72, 256, 256), (96, 256, 256)):
        image, maps = scene(shape, 8)
        A, x = mr.Sense(maps.to(device), mask=lines(shape, 5).to(device)), image
        x = x.to(device)
        N = A.N
        size = "x".join(map(str, shape))
        compare(f"thin {size}", {"product": lambda _, N=N, x=x: N(x)}, device, 1, 30)


def starts(device):
    """A whole solve that is short: planning, and what is made for it, counts."""
    for shape, coils in (((32, 64, 64), 8), ((128, 128, 128), 8)):
        image, maps = scene(shape, coils)
        A = mr.Sense(maps.to(device), mask=lines(shape, 5).to(device))
        b = A.N(image.to(device))
        size = "x".join(map(str, shape))
        tv = mr.priors.TotalVariation((-3, -2, -1), 1e-3)
        for name, run in {
            "CG": lambda _, A=A, b=b: mr.cg(A.N, b, lam=1e-3, iters=5),
            "FISTA": lambda _, A=A, b=b: mr.fista(
                A.N, b, mr.priors.Wavelet((-3, -2, -1), 1e-3), step=0.5, iters=5
            ),
            "ADMM": lambda _, A=A, b=b, tv=tv: mr.admm(
                A.N, b, tv, rho=0.1, iters=2, cg_iters=3
            ),
        }.items():
            compare(
                f"a whole short solve {name} {size}", {"default": run}, device, 1, 15
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--small", action="store_true", help="sizes for a processor")
    kinds = ["plain", "phase", "real", "shots", "segments", "starts"]
    kinds += ["weights", "thin"]
    p.add_argument("--only", nargs="+", default=kinds, choices=kinds)
    a = p.parse_args()
    with torch.no_grad():
        for kind in a.only:
            if kind == "starts":
                starts(a.device)
            elif kind == "thin":
                thin(a.device)
            elif kind == "weights":
                for shape in SHAPES[: 1 if a.small else None]:
                    weighted(shape, 8, a.device)
            elif kind == "segments":
                segments((192, 192), 8, 60, 6, a.device)
                if not a.small:
                    segments((256, 256), 12, 20, 8, a.device)
                    segments((96, 96, 96), 6, 1500, 6, a.device, 5)
                    segments((128, 128, 128), 8, 400, 6, a.device, 5)
            else:
                for shape in SHAPES[: 1 if a.small else None]:
                    around(kind, shape, 8, a.device)


if __name__ == "__main__":
    main()
