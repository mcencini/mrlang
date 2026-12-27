"""Fits of image series with a spoke or two an image, unknown coils: the gradient of a
Gauss-Newton step, a product with its normal operator, and four steps of CG.

    python bench/few_samples.py --device cuda --room 8 16 32

Runs on older versions of mrlang too, for a comparison.  ``--room``: MiB of coil images
that a card holds at a time (`FrameByFrame.TOGETHER`).  Memory: what each case adds at
its peak to its own arrays.
"""

import argparse
import time

import mrlang as mr
import torch
from mrlang import _joint
from mrlang._model import _Problem

#: Model, matrix, coils, images, spokes an image.
CASES = [
    ("T1", 192, 8, 100, 1),
    ("T1", 192, 8, 400, 1),
    ("T1", 256, 8, 100, 2),
    ("T1", 320, 12, 60, 2),
    ("echoes", 192, 8, 100, 1),
]


def case(kind: str, n: int, coils: int, images: int, spokes: int, device: str):
    shape, g = (n, n), torch.Generator().manual_seed(1)
    if kind == "T1":
        M = mr.LookLocker(torch.linspace(0.02, 4, images, device=device), shape)
    else:
        late = 2e-3 * torch.arange(1, 6, device=device)
        after = torch.linspace(0.03, 4, images // 5, device=device)
        M = mr.InversionMultiEcho(after, late, shape)
    G = mr.JointCoils(M, coils)
    angle = 2.399963 * torch.arange(images * spokes).reshape(images, spokes, 1)
    r = torch.linspace(-0.5, 0.5, 2 * n) * n
    k = torch.stack([r * angle.cos(), r * angle.sin()], -1).to(device)
    F = mr.DynamicNUFFT(k, G.oshape) @ G

    def some(shape):
        return torch.randn(shape, dtype=torch.complex64, generator=g).to(device)

    x = some(G.ishape)
    x[: M.ishape[0]] = x[: M.ishape[0]].abs() + 0.5
    return _Problem(F, some(F.oshape)), x, some(G.ishape)


def timed(f, device: str, repeats: int):
    """The least time, ms, what it adds at its peak, MiB, and what it returns."""
    cuda, best, out = device == "cuda", float("inf"), f()
    held = 0
    for _ in range(repeats):
        out = None
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        out = f()
        if cuda:
            torch.cuda.synchronize()
            held = (torch.cuda.max_memory_allocated() - before) / 2**20
        best = min(best, 1e3 * (time.perf_counter() - start))
    return best, held, out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--room", type=int, nargs="+", default=[0])
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    ways = _joint.FrameByFrame
    for one in CASES:
        for room in args.room:
            if room:
                ways.TOGETHER = {**ways.TOGETHER, args.device: room << 20}
            problem, x, d = case(*one, args.device)
            line = f"{one[0]:6s} {one[1]}^2 {one[2]} coils {one[3]} x {one[4]} spokes"
            line += f" room {room or 'own'}:"
            step = timed(lambda p=problem, x=x: p.step(x), args.device, 3)
            (b, N, _), sums = step[2], []
            each = [("gradient", step)]
            each.append(
                ("product", timed(lambda N=N, d=d: N(d), args.device, args.repeats))
            )
            solve = timed(
                lambda N=N, b=b: mr.cg(N, b, iters=4, lam=0.1), args.device, 3
            )
            each.append(("4 CG", solve))
            for name, (ms, held, out) in each:
                line += f"  {name} {ms:.2f} ms {held:.0f} MiB"
                out = out[0] if isinstance(out, tuple) else out
                sums.append(f"{float(out.norm()):.6g}")
            print(line, "  norms", *sums, flush=True)


if __name__ == "__main__":
    main()
