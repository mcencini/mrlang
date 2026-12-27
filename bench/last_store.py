"""What is won where an encoding's last store does more: all coils of a few places
together (runtime/cuda/lines/strips.cuh), and FISTA's gradient step in the store.  Also
the image of slices that is read once for all coils (plane.cuh).

    PYTHONPATH=src python bench/last_store.py product RANK N COILS [KERNEL]
    PYTHONPATH=src python bench/last_store.py solve CASE

A product of lines of a volume with and without MRLANG_STRIPS, or an iteration of a case
of bench/cases.py (or of "frames", FISTA on 64 of 256 x 256) with and without that and
MRLANG_STEP_INSIDE, and both without a basis with and without MRLANG_PLANES_HELD, in one
process and one library.  Maps kept as kernels are made in
those blocks alone: compare with the src of an earlier commit.  A line of JSON for each,
with the time, PyTorch's peak beyond what was held, and the distance from the first.
Every way is taken twice, in turn, so that a drift shows.
"""

import argparse
import itertools
import json
import os
import statistics
import time
from dataclasses import replace

import cases
import mrlang as mr
import torch

LLR = cases.CASES["fista-llr-lines-192x192x192-c8-r4-k24"]


def timed(run, repeats: int):
    """What it returns, ms (median and least), and the peak in MiB."""
    out = run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    held, took = torch.cuda.memory_allocated(), []
    for _ in range(repeats):
        start = time.perf_counter()
        out = run()
        torch.cuda.synchronize()
        took.append(1e3 * (time.perf_counter() - start))
    peak = (torch.cuda.max_memory_allocated() - held) / 2**20
    return out, statistics.median(took), min(took), peak


def compare(what: dict, run, switches, each: int = 1, repeats: int = 12) -> None:
    first = None
    for _ in range(2):
        for values in itertools.product("01", repeat=len(switches)):
            os.environ.update(zip(switches, values, strict=True))
            out, middle, least, peak = timed(run, repeats)
            first = out.clone() if first is None else first
            row = what | dict(zip(switches, values, strict=True))
            row |= {"ms": round(middle / each, 3), "least": round(least / each, 3)}
            row |= {"peak_mib": round(peak, 1)}
            row |= {"off": float((out - first).norm() / first.norm())}
            print(json.dumps(row), flush=True)


def product(rank: int, n: int, coils: int, kernel: int) -> None:
    c = replace(LLR, shape=(n,) * 3, coils=coils, rank=rank, kernels=kernel)
    device = torch.device("cuda")
    maps, x, mask = cases._lines(c, device)
    basis = {"basis": cases._basis(rank, cases.FRAMES, device)} if rank > 1 else {}
    N = cases._sense(c, maps, mask=mask, **basis).N
    what = {"rank": rank, "n": n, "coils": coils, "kernel": kernel}
    switches = ["MRLANG_STRIPS"] if not kernel else []
    if rank == 1:
        switches.append("MRLANG_PLANES_HELD")
    compare(what, lambda: N(x), switches)
    print(N.plan(), flush=True)


def frames(count: int, n: int, coils: int, device: str):
    """FISTA for frames of one slice, each with a third of the lines of its own."""
    c = replace(LLR, shape=(coils, n, n), coils=coils, rank=1, kernels=0)
    maps, x = cases._scene(c, device)
    maps, x = maps[:, coils // 2].clone(), x[coils // 2].expand(count, n, n).clone()
    lines = torch.arange(n)[None] % 3 == torch.arange(count)[:, None] % 3
    lines[:, 7 * n // 16 : 9 * n // 16] = True
    mask = lines[:, :, None].float().to(device)
    N = mr.Sense(maps, (count, n, n), mask=mask).N
    b = N(x)
    step, weight = 0.95 / float(mr.max_eig(N, b)), 1e-3 * float(b.abs().max())
    prior = mr.priors.L1(weight)
    return lambda: mr.fista(N, b, prior, step=step, iters=5, tol=0.0)


def solve(case: str) -> None:
    what, switches = {"case": case}, ["MRLANG_STEP_INSIDE"]
    if case == "frames":
        return compare(what, frames(64, 256, 8, "cuda"), switches, 5, 6)
    c = cases.CASES[case]
    if c.rank > 1 and not c.kernels:
        switches.insert(0, "MRLANG_STRIPS")
    if c.rank == 1:
        switches.append("MRLANG_PLANES_HELD")
    compare(what, c.build(c.data("cuda")).apply, switches, c.iters, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    how = parser.add_subparsers(dest="how", required=True)
    one = how.add_parser("product")
    for word in ("rank", "n", "coils"):
        one.add_argument(word, type=int)
    one.add_argument("kernel", type=int, nargs="?", default=0)
    how.add_parser("solve").add_argument("case", choices=["frames", *cases.CASES])
    args = vars(parser.parse_args())
    {"product": product, "solve": solve}[args.pop("how")](**args)


if __name__ == "__main__":
    main()
