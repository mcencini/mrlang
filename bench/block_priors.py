"""Priors on image blocks and the average of two: the proximal step and its gradient by
themselves, and an iteration of FISTA whose operator is one multiplication.

    python bench/block_priors.py [--device cpu] [--card 8G] [--only 4x128]
"""

import argparse
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import Taken, peak  # noqa: E402
from mrlang import _stream  # noqa: E402

P = mr.priors
SHAPES = [(4, 128, 128, 128), (4, 256, 256, 256), (8, 256, 256), (32, 256, 256)]


class CalledBack(P.Average):
    """The same average, by Python."""


def cases(shape):
    space = tuple(range(1 - len(shape), 0))
    whole = (shape[0],) + (8,) * len(space)

    def low():
        return P.LocallyLowRank(space, 0.01, 0, scaled=False)

    def sparse():
        return P.LocallySparse(space, 0.01, 0)

    def waves():
        return P.Wavelet(space, 0.01, 0)

    return {
        "low rank": low,
        "blocks, joint": sparse,
        "blocks, first axis too": lambda: P.LocallySparse(
            tuple(range(len(shape))), 0.01, block=whole
        ),
        "wavelet, joint": waves,
        "low rank + blocks": lambda: P.Average(low(), sparse()),
        "low rank + blocks, Python": lambda: CalledBack(low(), sparse()),
        "low rank + wavelet": lambda: P.Average(low(), waves()),
    }


def timed(f, cuda, runs):
    times = []
    for _ in range(runs + 1):
        start = time.perf_counter()
        f()
        if cuda:
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times[1:])


def measured(prior, x, v, half, cuda, runs) -> list[str]:
    def step():
        prior.prox(v, 1.0)

    def both():
        y = x.clone().requires_grad_()
        prior.prox(y, 1.0).abs().square().sum().backward()

    def solve(n):
        return lambda: mr.fista(half, x, prior, iters=n)

    def with_memory(ms, f):
        return f"{ms:8.1f}" + (" ({:.0f}, {:.0f})".format(*peak(f)) if cuda else "")

    shown = [with_memory(timed(f, cuda, runs), f) for f in (step, both)]
    ms = (timed(solve(12), cuda, 3) - timed(solve(2), cuda, 3)) / 10
    return [*shown, with_memory(ms, solve(3))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--card", help="leave only this much of the card free")
    p.add_argument("--only", default="", help="shapes that begin so")
    p.add_argument("--runs", type=int, default=5)
    a = p.parse_args()
    cuda = a.device == "cuda"
    if a.card:
        torch.zeros(1, device="cuda")
        left = torch.cuda.mem_get_info()[0] - _stream._bytes(a.card)
        ballast = Taken(left)  # noqa: F841
    print(
        "ms, and on a card MiB (PyTorch's, the card's): step; step and gradient; FISTA"
    )
    for shape in SHAPES:
        name = "x".join(map(str, shape))
        if not name.startswith(a.only):
            continue
        g = torch.Generator(a.device).manual_seed(0)
        x = torch.randn(shape, dtype=torch.complex64, device=a.device, generator=g)
        x += 3 * x[:1].clone()
        half = mr.Diagonal(torch.full(shape, 0.7 + 0j, device=a.device)).N
        print(f"{name}, {x.numel() / 2**17:.0f} MiB")
        for what, make in cases(shape).items():
            prior, v = make(), x.clone()
            shown = measured(prior, x, v, half, cuda, a.runs)
            print(f"  {what:27s}" + " |".join(shown), flush=True)


if __name__ == "__main__":
    main()
