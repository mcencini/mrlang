"""Off-resonance off the grid, 9 to 30 images beside each other: the chains of NUFFTs
against one operator, and every way of the planner for the one operator, by name.
Issue 412. ``python segments_ways.py [cuda|cpu] [small]``: a minute on a card."""

import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _composed, _encodings, _lattice
from mrlang._call import extension

DEVICE = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda")
CARD, SMALL = DEVICE.type == "cuda", "small" in sys.argv
TRUE, STACKED = extension(), [False]


class Asked:
    def __getattr__(self, name):
        if name == "segments_stacked":
            return lambda *given: STACKED[0]
        return getattr(TRUE, name)


_encodings.extension = lambda: Asked()


def timed(f, x):
    def run(k):
        if CARD:
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(k):
            f(x)
        if CARD:
            torch.cuda.synchronize()
        return (time.perf_counter() - start) / k * 1e3

    for _ in range(4):
        f(x)
    k = 2 if SMALL else 10
    if CARD:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    out = statistics.median(run(k) for _ in range(5))
    peak = (torch.cuda.max_memory_allocated() - before) >> 20 if CARD else 0
    return out, peak


def case(n, coils, segments, rank, spokes, readout):
    g = torch.Generator().manual_seed(1)
    def draw(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(DEVICE)

    maps, frames = draw(coils, n, n), 24
    traj = ((torch.rand(frames, spokes // frames, readout, 2, generator=g) - 0.5) * n).to(DEVICE)
    basis = torch.linalg.qr(torch.randn(frames, rank, generator=g))[0].T.contiguous().to(DEVICE)
    b, c = draw(segments, readout), draw(segments, n, n)
    x, want = draw(rank, n, n), None
    print(f"\n{n}^2, {coils} coils, {segments} segments x rank {rank}, "
          f"{spokes * readout / n**2:.2f} samples a voxel", flush=True)
    for STACKED[0] in (False, True):
        A = mr.Sense(maps, (rank, n, n), traj=traj, basis=basis)
        N = mr.FieldCorrected(A, coefficients=(b, c)).N
        y = N(x)
        want = y if want is None else want
        away = float((y - want).norm() / want.norm())
        print("  %-60s %8.3f ms %5d MiB  %.1e" % (
            "one operator" if STACKED[0] else "chains", *timed(N, x), away), flush=True)
    print(N.plan(DEVICE.type))
    op = _lattice.stand_in(N, DEVICE)
    for name, way in _composed._every_way(op, DEVICE, True).items():
        if isinstance(way, str):
            print(f"  {name[:100]}: {way}")
            continue
        try:
            away = float((way(x) - want).norm() / want.norm())
            print("  %-60s %8.3f ms %5d MiB  %.1e" % (name[-100:], *timed(way, x), away), flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"  {name[-100:]}: {type(error).__name__} {str(error)[:120]}")


if SMALL:
    case(32, 4, 4, 4, 24, 64)
else:
    case(256, 8, 4, 4, 192, 256)
    case(256, 8, 3, 3, 192, 256)
    case(192, 8, 6, 5, 480, 192)
    case(256, 8, 6, 5, 768, 256)
