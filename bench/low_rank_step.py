"""The proximal step of the locally low-rank prior by itself: time and peak memory
beside the image, against `eigh` on groups of blocks and against bartorch.

    python bench/low_rank_step.py [--card 8G] [--against eigh bartorch] [--only 4x256]
        [--gradient]
"""

import argparse
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import Taken  # noqa: E402
from mrlang import _priors, _stream  # noqa: E402

CASES = [  # contrasts or coefficients, space, block, overlapping
    (4, (256, 256, 256), 8, False),  # BART's block
    (4, (256, 256, 256), 5, False),  # riesling's
    (5, (256, 256, 256), 8, False),
    (6, (256, 256, 256), 8, False),
    (7, (192, 192, 192), 8, False),
    (8, (256, 256, 256), 8, False),
    (16, (192, 192, 192), 8, False),
    (32, (128, 128, 128), 8, False),
    (4, (256, 256), 8, False),
    (32, (256, 256), 8, False),
    (32, (256, 256), 16, False),
    (48, (256, 256), 8, False),
    (200, (256, 256), 8, False),
    (4, (64, 64, 64), 8, True),
    (4, (256, 256, 256), 8, True),
    (6, (192, 192, 192), 8, True),
    (8, (192, 192, 192), 8, True),
    (4, (256, 256), 8, True),
    (32, (256, 256), 8, True),
    (32, (256, 256), 16, True),
]


def timed(f, x, cuda, runs):
    """The median time in ms, the peak beside `x` in MiB, and the result."""
    times = []
    for turn in range(runs + 1):
        v = x.clone()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            held = torch.cuda.memory_allocated()
        start = time.perf_counter()
        out = f(v)
        if cuda:
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
        if turn == 0 and times[0] > 2000:
            break
        if turn < runs:
            del out
    peak = (torch.cuda.max_memory_allocated() - held) / 2**20 if cuda else 0.0
    return statistics.median(times[1:] or times), peak, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--card", help="leave only this much of the card free")
    p.add_argument("--against", nargs="*", default=[], choices=("eigh", "bartorch"))
    p.add_argument("--only", default="", help="cases whose name begins so")
    p.add_argument("--gradient", action="store_true", help="the step and back")
    p.add_argument("--runs", type=int, default=7)
    a = p.parse_args()
    cuda = a.device == "cuda"
    if cuda:
        torch.zeros(1, device="cuda")
    if a.card:
        left = torch.cuda.mem_get_info()[0] - _stream._bytes(a.card)
        ballast = Taken(left)  # noqa: F841
    print("matrices; for each: ms, peak beside the image in MiB, difference")
    for k, space, block, overlapping in CASES:
        name = f"{k}x{'x'.join(map(str, space))} b{block}" + " all" * overlapping
        if not name.startswith(a.only):
            continue
        g = torch.Generator(a.device).manual_seed(0)
        few = torch.randn(
            (min(k, 3), *space), dtype=torch.complex64, device=a.device, generator=g
        )
        mix = torch.randn(
            (k, min(k, 3)), dtype=torch.complex64, device=a.device, generator=g
        )
        x = torch.tensordot(mix, few, 1)
        del few
        x += torch.randn(x.shape, dtype=x.dtype, device=a.device, generator=g)
        axes = tuple(range(1, 1 + len(space)))
        n = block ** len(space)
        options = {"block": block, "overlapping": overlapping, "randshift": False}
        prior = mr.priors.LocallyLowRank(axes, 1.0, **options, scaled=False)
        # BART drops blocks it should not where a threshold on complex values is
        # higher: its bound on them is of X X^T, not of X X^H (batchsvd.c).
        t = 0.7 * max(k, n) ** 0.5

        def step(v, p=prior, t=t):
            if not a.gradient:
                return p.prox(v, t)
            leaf = v.requires_grad_()
            return torch.autograd.grad(p.prox(leaf, t), leaf, x)[0]  # noqa: B023

        ms, peak, want = timed(step, x, cuda, a.runs)
        row = f"{name:24s} {min(k, n):3d}x{max(k, n):<4d}  {ms:9.2f} {peak:7.0f}"
        others = {}
        if "eigh" in a.against and not (overlapping and len(space) == 3):

            def by_eigh(v, step=step):
                held, _priors._COMPILED_UP_TO = _priors._COMPILED_UP_TO, {}
                try:
                    return step(v)
                finally:
                    _priors._COMPILED_UP_TO = held

            others["eigh"] = by_eigh
        if "bartorch" in a.against and not (overlapping and x.numel() > 2**22):
            from bartorch import priors

            theirs = priors.LocallyLowRank(axes, 1.0, axes, **options)
            width = prior.weight  # BART scales the threshold by the blocks' size
            prior.scaled = True
            width, prior.scaled = prior._grid(x.shape)[2] / width, False
            others["bartorch"] = lambda v, p=theirs, t=t / width: p.prox(v, t)
        for other, f in others.items():
            try:
                ms, peak, out = timed(f, x, cuda, a.runs)
                error = float((out - want).norm() / want.norm())
                row += f" | {other} {ms:9.2f} {peak:7.0f} {error:.0e}"
            except RuntimeError as e:  # out of memory
                row += f" | {other} {str(e).splitlines()[0][:40]}"
        print(row, flush=True)


main()
