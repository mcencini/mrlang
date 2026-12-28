"""The step of low rank among similar patches: seconds, and the memory it takes beside
the image.

    PYTHONPATH=src python src/tests/bench_similar.py [--device cuda] [--gradient]
"""

import argparse
import math
import pathlib
import time

import mrlang as mr
import torch

MIB = 1 << 20
STATUS, CLEAR = pathlib.Path("/proc/self/status"), pathlib.Path("/proc/self/clear_refs")


def _status(name):
    return int(STATUS.read_text().split(name + ":")[1].split()[0]) / 1024


def peak():
    return _status("VmHWM")


def held():
    """What the process holds now, which its peak is counted from again (Linux)."""
    CLEAR.write_text("5")
    return _status("VmRSS")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, nargs="+", default=[192, 192, 192])
    p.add_argument("--contrasts", type=int, default=5)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--similar", type=int, default=20)
    p.add_argument("--search", type=int, default=7)
    p.add_argument("--like", action="store_true", help="patches compared in one image")
    p.add_argument("--gradient", action="store_true")
    a = p.parse_args()
    size = a.size * 3 if len(a.size) == 1 else a.size
    cuda = a.device == "cuda"
    g = torch.Generator().manual_seed(0)
    at = torch.meshgrid(*(torch.linspace(0, 9, n) for n in size), indexing="ij")
    x = torch.sin(sum(at)).add(2).to(torch.complex64).expand(a.contrasts, *size).clone()
    del at
    x += 0.1 * torch.randn(x.shape, dtype=x.dtype, generator=g)
    x = x.to(a.device)
    like = x[0].clone() if a.like else None
    prior = mr.priors.SimilarPatches(
        tuple(range(1, 1 + len(size))),
        0.1,
        **{"block": a.block, "similar": a.similar, "search": a.search, "like": like},
    )

    def used():
        if cuda:
            return torch.cuda.max_memory_allocated() / MIB
        return peak()

    def timed(name, run):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated() / MIB if cuda else held()
        start = time.perf_counter()
        out = run()
        if cuda:
            torch.cuda.synchronize()
        s = time.perf_counter() - start
        print(f"| {name} | {s:.3f} s | {used() - before:.0f} MiB |", flush=True)
        return out

    print(f"image {math.prod(x.shape) * 8 / MIB:.0f} MiB")
    if a.gradient:
        x.requires_grad_()
        y = timed("step, recorded", lambda: prior.prox(x, 1.0))
        timed("gradient", lambda: torch.autograd.grad(y, x, y.detach()))
        return
    for name in ("first step", "step", "step"):
        x = timed(name, lambda x=x: prior.prox(x, 1.0))


if __name__ == "__main__":
    main()
