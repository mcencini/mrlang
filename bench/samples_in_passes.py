"""Samples off the grid by every way there is: images, times and memory.

    python bench/samples_in_passes.py [--sizes 128 192 256] [--coils 8] [--device cuda]

For planes and volumes with coil maps, with and without a basis, the encoding, its
adjoint and the two together run by the kernels of their parts and by every way there is
through the general passes (``_composed.ways``).  Each answer is compared with that
on the processor at a finer tolerance.  One line of JSON per way: the median time, the
memory held beside input and output, and which one mrlang takes by itself.
"""

import argparse
import json
import math
import time

import mrlang as mr
import torch
from mrlang import _composed, _runtime


def spokes(shape, seed):
    """Radial spokes in random directions, a sample a grid point."""
    g = torch.Generator().manual_seed(seed)
    n, d = shape[-1], len(shape)
    many = max(16, math.prod(shape) // (4 * n))
    way = torch.randn(many, d, generator=g)
    way = way / way.norm(dim=1, keepdim=True)
    radius = (torch.arange(n) - n // 2) / n
    return radius[None, :, None] * way[:, None] * torch.tensor(shape[::-1])


def encoding(shape, coils, rank, device, **how):
    g = torch.Generator().manual_seed(coils + rank)
    traj = spokes(shape, 1)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    weights = (traj.norm(dim=-1) / shape[-1] + 0.01).to(torch.complex64)
    basis = None
    if rank > 1:
        basis = torch.randn(rank, len(traj), dtype=torch.complex64, generator=g)
        maps = maps[:, None]
    lead = (coils,) if rank == 1 else (coils, rank)
    image = shape if rank == 1 else (rank, *shape)
    given = {"weights": weights.to(device)}
    if basis is not None:
        given["basis"] = basis.to(device)
    F = mr.NUFFT(traj.to(device), (*lead, *shape), **given, **how)
    return F @ mr.Coils(maps.to(device), image)


def measured(run, x, repeats):
    card = x.is_cuda
    wait = torch.cuda.synchronize if card else (lambda: None)
    run(x)
    wait()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run(x)
        wait()
        times.append(time.perf_counter() - start)
    memory = None
    if card:
        # What the passes work in is the driver's, and not in PyTorch's counts.
        _runtime.release_scratch(x.device)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = run(x)
        memory = torch.cuda.max_memory_allocated() - before - y.nbytes
        memory += _runtime.release_scratch(x.device)
    return sorted(times)[len(times) // 2], memory


def main():
    parse = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parse.add_argument("--sizes", type=int, nargs="+", default=[128, 192, 256])
    parse.add_argument("--coils", type=int, default=8)
    parse.add_argument("--rank", type=int, nargs="+", default=[1, 4])
    parse.add_argument("--axes", type=int, nargs="+", default=[2, 3])
    parse.add_argument("--repeats", type=int, default=10)
    parse.add_argument("--device", default="cuda")
    given = parse.parse_args()
    device = torch.empty(0, device=given.device).device  # with its number
    for axes, n, rank in (
        (a, n, r) for a in given.axes for n in given.sizes for r in given.rank
    ):
        case = {"shape": (n,) * axes, "coils": given.coils, "rank": rank}

        def made(device, **how):
            A = encoding((n,) * axes, given.coils, rank, device, **how)  # noqa: B023
            return {"A": A, "A.H": A.H, "A.H A": A.H @ A}

        exact = made("cpu", tolerance=1e-6, upsampling=2.0)
        for name in exact:
            op = made(device)[name]
            g = torch.Generator().manual_seed(n)
            x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
            want, x = exact[name](x), x.to(device)
            ways = _composed.ways(op, device, lacking=False)
            for way in (None, _composed.PARTS, *ways):
                op = made(device)[name]
                try:
                    if way is not None:
                        _composed.force(op, device, way)
                    got = op(x).cpu()
                    seconds, memory = measured(op, x, given.repeats)
                except (ValueError, RuntimeError) as why:
                    said = {"refused": str(why)[:200]}
                else:
                    error = float((got - want).norm() / want.norm())
                    said = {"seconds": seconds, "memory": memory, "error": error}
                    took = said["took"] = _composed.told(op, x.device)["selected"]
                    if way not in (None, took):
                        raise SystemExit(f"{took!r} ran and not {way!r}")
                row = {**case, "op": name, "way": way or "by itself", **said}
                print(json.dumps(row), flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
