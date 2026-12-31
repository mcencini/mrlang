"""Radial samples with off-resonance on a card: ``mr.Segmented`` as chains and as one
operator, time and memory of A.N, beside what the scores say of both.

    python bench/schedule_data/after_final/segments.py [cuda|cpu] [first|all]

``cost::segments_stacked`` chooses between them by constants timed with kernels that are
no longer the ones that run: at 256^2, rank 4, 4 segments, A.N takes the chains, 16.4 ms
on an A40, and 0.60 ms without off-resonance.  The first case is that one."""

import math
import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _choices, _schedules

device = torch.device("cpu" if "cpu" in sys.argv else "cuda")
#: shape, coils, rank, segments, samples a voxel
CASES = [
    ((256, 256), 8, 4, 4, 6.25),
    ((256, 256), 8, 1, 6, 3.0),
    ((192, 192), 8, 5, 6, 4.0),
    ((256, 256), 8, 4, 2, 1.0),
    ((128, 128, 128), 4, 1, 6, 1.0),
]


def problem(shape, coils, rank, segments, per):
    g = torch.Generator().manual_seed(412)
    axes = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    maps = torch.stack(
        [
            torch.exp(
                -sum((a - math.cos(c + k)) ** 2 for k, a in enumerate(axes)) + 1j * c
            )
            for c in range(coils)
        ]
    ).to(torch.complex64)
    read = 2 * shape[-1]
    frames = max(int(per * math.prod(shape)) // read, 4)
    way = torch.randn(frames, len(shape), generator=g)
    way /= way.norm(dim=-1, keepdim=True)
    along = torch.linspace(-0.5, 0.5, read + 1)[:-1] * shape[-1]
    how = {"traj": way[:, None] * along[:, None]}
    if rank > 1:
        how["basis"] = torch.linalg.qr(torch.randn(frames, rank, generator=g))[0].T
        how["basis"] = how["basis"].contiguous()
    nodes = torch.linspace(0, 5e-3, segments)
    at = torch.linspace(0, segments - 1, read)
    b = (1 - (at - torch.arange(segments)[:, None]).abs()).clamp_min(0)
    field = 100 * torch.exp(-2 * sum(a**2 for a in axes))
    c = torch.exp(2j * math.pi * nodes.view(-1, *(1,) * len(shape)) * field)
    if rank > 1:
        c = c[:, None]
    b = b[:, None].to(torch.complex64)
    how = {k: v.to(device) for k, v in how.items()}
    return maps.to(device), how, b.to(device), c.to(torch.complex64).to(device)


def timed(call, times=20):
    if device.type == "cpu":
        times = 3

    def once():
        start = time.perf_counter()
        call()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - start)

    for _ in range(4):
        once()
    return statistics.median(once() for _ in range(times))


def said(shape, coils, images, samples):
    """The two by the score of an A40, in ms."""
    card = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    grid = _schedules.gridded(card, coils, images, shape, samples, 1e-3, 1.25)
    long = tuple(2 * n for n in shape)
    found = _schedules.found(card, coils, images, shape, long, storage=4, real=False)
    return 1e3 * grid.seconds, 1e3 * min(s.seconds for s in found)


@torch.no_grad()
def main():
    for case in CASES if "all" in sys.argv else CASES[:1]:
        shape, coils, rank, segments, per = case
        maps, how, b, c = problem(*case)
        A = mr.Sense(maps, **how)
        samples = math.prod(how["traj"].shape[:-1])
        both = said(shape, coils, rank * segments, samples)
        print(
            *case, "| score, chains {:.1f} ms, one {:.1f} ms".format(*both), flush=True
        )
        x = torch.randn(A.ishape, dtype=torch.complex64, device=device)
        first = None
        for form in ("chains", "basis", "auto"):
            N = mr.Segmented(A, b, c, form=form).N
            for _ in range(4):  # what is made at the first products is made
                y = N(x)
            first = y if first is None else first
            far = float((y - first).norm() / first.norm())
            peak = 0.0
            if device.type == "cuda":
                torch.cuda.synchronize()
                free = torch.cuda.mem_get_info(device)[0]
                torch.cuda.reset_peak_memory_stats()
                held = torch.cuda.memory_allocated()
                N(x)
                peak = (torch.cuda.max_memory_allocated() - held) / 2**20
                print(f"    free on the card {free / 2**30:.2f} GiB")
            ms = timed(lambda op=N, x=x: op(x))
            print(
                f"  {form:7s}{ms:9.2f} ms  {peak:8.1f} MiB  far {far:.1e}", flush=True
            )
            print("    " + str(N.plan(device)).replace("\n", "\n    ")[:900])
            del N, y


main()
