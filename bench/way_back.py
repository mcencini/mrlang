"""The gradient through a pulse train: time and memory of a kernel's sweep back.

    PYTHONPATH=src python bench/way_back.py [--device cuda] [--voxels 65536] [--by-hand]

For each class of kernels the gradient by the train and the tissue, of the signal and of
its derivatives by T1 and T2, which is what a design for precision needs.  ``--by-hand``
also times ``runtime/epg_adjoint.h`` and tells how far apart the two are.  The memory is
what is held beside the inputs: tensors, and what the card itself sets aside for the
stacks of the threads."""

import argparse
import functools
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))

import mrlang as mr  # noqa: E402
from mrlang import _adjoint  # noqa: E402
from test_models import tissue_with  # noqa: E402

PULSES = 500


def cases(voxels: int):
    g = torch.Generator().manual_seed(1)
    flips = 10 + 50 * torch.rand(PULSES, generator=g)
    spoiled = torch.arange(PULSES) ** 2 * 58.5 % 360
    crushed = dict(crusher_dephasing_rad=6.0, voxel_size_m=4e-3)

    def train(states, phases=spoiled, **how):
        return mr.MRF(flips, 12.0, TI=20.0, phases=phases, states=states, **how)

    yield "one axis, 12", train(12, 0.0), ""
    yield "one axis, 24", train(24, 0.0), ""
    yield "phases, 12", train(12), ""
    yield "phases, 24", train(24), ""
    yield "field", train(12), "field"
    yield "diffusion", train(12, **crushed), "diffusion"
    yield "flow", train(12, **crushed), "flow"
    yield "shaped", train(12, shape=mr.PulseShape.sinc(2.0)), ""
    for pools in ("pool B", "bound pool", "both pools"):
        yield pools, train(12), pools
    yield "all pools, flow", train(12, **crushed), "all pools, flow"


def measured(run, device, repeats: int):
    """The least time, the memory held on the way, and what came out."""
    card = device.type == "cuda"
    if card:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start, free = torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0]
        reserved = torch.cuda.memory_reserved()
    times = []
    for _ in range(repeats + 1):  # the first compiles
        out = None
        if card:
            torch.cuda.synchronize()
        t = time.perf_counter()
        out = run()
        if card:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    if not card:
        return min(times[1:]), 0, 0, out
    held = torch.cuda.max_memory_allocated() - start
    outside = free - torch.cuda.mem_get_info()[0]
    outside -= torch.cuda.memory_reserved() - reserved
    return min(times[1:]), held, outside, out


def by_hand(tables, tissue, cotangent, names):
    if not names:
        return _adjoint.adjoint(tables, tissue, cotangent[:, 0])
    parts = []
    for i, name in enumerate(names):
        one = {name: torch.ones_like(tissue[name])}
        change = cotangent[:, 0] if i == 0 else None
        parts.append(_adjoint.adjoint(tables, tissue, cotangent[:, 1 + i], one, change))
    return _adjoint._sum(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--voxels", type=int, default=256 * 256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--by-hand", action="store_true")
    parser.add_argument("--at-once", type=int, help="MiB of states kept on a card")
    args = parser.parse_args()
    if args.at_once:
        _adjoint.AT_ONCE = args.at_once << 20
    device = torch.device(args.device)
    print(f"{args.voxels} voxels, {PULSES} pulses; ms, MiB of tensors + of stacks")
    for title, sequence, what in cases(args.voxels):
        if args.only and not any(title.startswith(o) for o in args.only):
            continue
        few = tissue_with(what, 21)
        at = torch.arange(args.voxels) % 21
        tissue = {k: v[at].to(device) for k, v in few.items()}
        tables = sequence.tables_to_differentiate(tuple(tissue))
        for names in ((), ("T1", "T2")):
            g = torch.Generator(device).manual_seed(3)
            shape = (tables.samples, 1 + len(names), args.voxels)
            v = torch.randn(shape, dtype=torch.complex64, generator=g, device=device)
            ways = {"compiler": _adjoint._back}
            if args.by_hand:
                ways = {"by hand": by_hand} | ways
            line, outs = f"{title:16s} {'+ T1, T2' if names else '':8s}", []
            for how, way in ways.items():
                try:
                    t, held, outside, out = measured(
                        functools.partial(way, tables, tissue, v, names),
                        device,
                        args.repeats,
                    )
                except (RuntimeError, NotImplementedError) as e:
                    line += f"   {how}: {str(e)[:60]}"
                    continue
                outs.append(out)
                line += f"   {how} {1e3 * t:8.2f} ms"
                if device.type == "cuda":
                    line += f" {held / 2**20:5.0f} + {outside / 2**20:4.0f} MiB"
            if len(outs) == 2:
                (a, x), (b, y) = outs
                sizes = {k: float(x[k].norm()) for k in x}
                some = 1e-6 * max(sizes.values())  # an echo does not see B0
                worst = max(
                    float((x[k] - y[k]).norm()) / n
                    for k, n in sizes.items()
                    if n > some
                )
                away = float((a - b).norm() / a.norm())
                line += f"   apart {away:.0e}, tissue {worst:.0e}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
