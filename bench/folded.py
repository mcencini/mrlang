"""Regular patterns, and patterns alike along an axis: the general passes against the
kernels a card takes by default.

    python bench/folded.py --device cuda --size 256 [--only regular] [--ways N,A,AH]

Volumes of ``size`` cubed.  Time of one application, the median of ``--repeat``, and
the memory at the highest beside image and maps.  ``MRLANG_COMPOSED=0`` is the kernels'
side; nothing is chosen by a trial.
"""

import argparse
import gc
import os
import time

import mrlang as mr
import torch
from mrlang import _composed, _lattice


def lattice(y: int, x: int, ry: int, rx: int, shift: int = 0, first: int = 0):
    """Every ``ry``-th line and ``rx``-th partition, ``shift`` further at each next line."""
    j, i = torch.arange(y)[:, None], torch.arange(x)[None]
    return ((j % ry == 0) & ((i - j // ry * shift) % rx == 0) & (j >= first)).float()


def patterns(n: int):
    """Name, shape and mask."""
    m = n - n % 12
    yield "regular 2 x 2", (n, n, n), lattice(n, n, 2, 2)[None]
    yield "regular 4", (n, n, n), lattice(n, n, 4, 1)[None]
    yield "regular 2 x 2 shifted", (n, n, n), lattice(n, n, 2, 2, 1)[None]
    yield "regular 3 x 2", (n, m, n), lattice(m, n, 3, 2)[None]
    yield "regular 12 x 2", (n, m, n), lattice(m, n, 12, 2)[None]
    yield "regular 2 x 2, partial", (n, n, n), lattice(n, n, 2, 2, 0, n * 3 // 8)[None]
    g = torch.Generator().manual_seed(0)
    for name, shape in (
        ("alike, readout first", (1, n, n)),
        ("alike, readout middle", (n, 1, n)),
        ("alike, readout last", (n, n, 1)),
    ):
        yield name, (n, n, n), (torch.rand(*shape, generator=g) < 0.4).float()
    for name, shape in (
        ("flat, one plane", (1, n, n)),
        ("flat, 64 slices", (64, n, n)),
    ):
        yield name, shape, (torch.rand(1, n, n, generator=g) < 0.4).float()


def timed(run, x, repeat: int, card: bool):
    """The output, milliseconds and MiB at the highest beside what was held before."""
    run(x)
    gc.collect()
    if card:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    took, y = [], None
    for _ in range(repeat):
        del y
        start = time.perf_counter()
        y = run(x)
        if card:
            torch.cuda.synchronize()
        took.append(time.perf_counter() - start)
    more = (torch.cuda.max_memory_allocated() - before) / 2**20 if card else 0
    return y, 1e3 * sorted(took)[repeat // 2], more


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--repeat", type=int, default=11)
    p.add_argument("--only", default="")
    p.add_argument("--ways", default="N")
    args = p.parse_args()
    card = args.device == "cuda"
    device = torch.device("cuda", torch.cuda.current_device()) if card else "cpu"
    device = torch.device(device)
    print(mr.__file__)
    for name, shape, mask in patterns(args.size):
        if args.only not in name:
            continue
        g = torch.Generator().manual_seed(1)
        maps = torch.randn(args.coils, *shape, dtype=torch.complex64, generator=g)
        A = mr.Sense(maps.to(device), mask=mask.to(device))
        for way in args.ways.split(","):
            op = {"N": A.N, "A": A, "AH": A.H}[way]
            x = torch.randn(op.ishape, dtype=torch.complex64, device=device)
            os.environ["MRLANG_COMPOSED"] = "0"
            want, kernels, held = timed(op, x, args.repeat, card)
            del os.environ["MRLANG_COMPOSED"]
            made = _composed.composed(_lattice.stand_in(op, device), device)
            if isinstance(made, str):
                print(f"{name:24} {way:2} {kernels:8.2f} ms, no passes: {made}")
                continue
            got, passes, work = timed(made._apply_native, x, args.repeat, card)
            off = float((got - want).norm() / want.norm())
            print(
                f"{name:24} {way:2} kernels {kernels:8.2f} ms {held:6.0f} MiB   "
                f"passes {passes:8.2f} ms {work:6.0f} MiB ({made.passes} passes, "
                f"{100 * (passes / kernels - 1):+.0f} %)   {off:.0e} apart",
                flush=True,
            )
            del op, x, want, got, made
        del A, maps


if __name__ == "__main__":
    main()
