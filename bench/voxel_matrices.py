"""The matrices of ``mr.Voxelwise``: made of all images' derivatives, factored, and
applied once.

    python bench/voxel_matrices.py [--size 192] [--images 60] [--device cuda]

A line a kind of derivative: ms (the median of 15) and the MiB a call holds at its peak,
its result included, of ``matrices`` (`Between.coupled`), ``factor`` (making a
`WithinVoxels`) and ``apply``, and the largest relative errors of the first and the last
against double precision, over every 97th voxel.  ``reads_mib`` is what the first has
to read: with the card's bandwidth, the least that it can take.
"""

import argparse
import functools
import json
import statistics
import time

import torch
from mrlang._between import Between
from mrlang._precond import WithinVoxels
from mrlang._samples import Factors

KINDS = ("amplitude", "half", "complex", "decay")
MAPS = 3


def noise(shape, device, dtype=torch.complex64, seed=0):
    made = torch.Generator(device).manual_seed(seed)
    return torch.randn(shape, dtype=dtype, device=device, generator=made)


def derivatives(kind, images, voxels, device):
    """The signal and its derivatives as the models give them."""
    if kind == "decay":
        maps = noise((MAPS, voxels), device)
        rates = noise((1, voxels), device, torch.float32, 3).abs_()
        times = torch.linspace(0, 5, images, device=device)
        both = (noise((images, MAPS), device, seed=n) for n in (1, 2))
        return None, Factors(maps, *both, times, rates)
    s = noise((voxels,) if kind == "amplitude" else (images, voxels), device)
    if kind == "complex":
        return s, noise((images, MAPS, voxels), device, seed=1)
    w = torch.empty((images, MAPS, voxels), dtype=torch.bfloat16, device=device)
    for t in range(images):
        w[t] = noise((MAPS, voxels), device, torch.float32, t + 1)
    return s, w


def matrices_error(kind, w, density, got):
    """``got`` against the sums in double precision."""
    some = slice(None, None, 97)
    if kind == "decay":  # as `Factors` says
        fall = torch.exp(-w.after[:, None] * w.rates[0, some])
        w = w.a[..., None] + w.b[..., None] * fall[:, None]
    else:
        w = w[..., some]
    w = w.to(torch.complex128)
    d = torch.tensor(density, dtype=torch.float64, device=got.device)
    want = torch.einsum("t,tiv,tjv->ijv", d.to(w.dtype), w.conj(), w).real
    at = torch.tril_indices(MAPS, MAPS)
    want = want[at[0], at[1]]
    got = got[: len(want), some].double()
    return float((got - want).norm() / want.norm())


def apply_error(M, B, x, y, shift):
    """``(B + shift) y`` against ``x``: what the inverse in bfloat16 leaves."""
    some = slice(None, None, 97)
    full = torch.empty((MAPS, MAPS, B[0, some].numel()), device=B.device).double()
    at = torch.tril_indices(MAPS, MAPS)
    full[at[0], at[1]] = full[at[1], at[0]] = B[: at.shape[1], some].double()
    full[range(MAPS), range(MAPS)] += shift
    y, x = (v.view(MAPS, -1)[:, some].to(torch.complex128) for v in (y, x))
    back = torch.einsum("ijv,jv->iv", full.to(y.dtype), y)
    return float((back - x).norm() / x.norm())


def timed(call, device, repeats=15):
    cuda = device.type == "cuda"
    out = call()
    spent = []
    for _ in range(repeats if cuda else 4):
        out = None
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = call()
        if cuda:
            torch.cuda.synchronize()
        spent.append(1e3 * (time.perf_counter() - start))
    peak = None
    if cuda:
        out = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated()
        out = call()
        peak = round((torch.cuda.max_memory_allocated() - held) / 2**20)
    return out, round(statistics.median(spent), 3), peak


def run(kind, size, images, device):
    voxels = size**3
    density = [1.0 + t / images for t in range(images)]
    s, w = derivatives(kind, images, voxels, device)
    one = torch.ones((1, voxels), dtype=torch.complex64, device=device)
    row = {"kind": kind, "size": size, "images": images}
    arrays = (w.x, w.rates) if kind == "decay" else (s, w)
    row["reads_mib"] = round(sum(v.nbytes for v in arrays) / 2**20)
    B, row["matrices_ms"], row["matrices_mib"] = timed(
        functools.partial(Between(s, w, one).coupled, density), device
    )
    row["matrices_error"] = f"{matrices_error(kind, w, density, B):.1e}"
    del s, w, arrays
    shape, order = (MAPS, size, size, size), list(range(MAPS))
    scale = torch.ones(shape[1:], dtype=torch.complex64, device=device)
    shift = 0.1 * float(B[0].mean())
    B = B.view(-1, *shape[1:])

    def factor():
        return WithinVoxels(shape, B, order, 0, scale, shift, shift=shift)

    M, row["factor_ms"], row["factor_mib"] = timed(factor, device)
    x = noise(shape, device, seed=5)
    y, row["apply_ms"], row["apply_mib"] = timed(lambda: M(x), device)
    row["apply_error"] = f"{apply_error(M, B.flatten(1), x, y, shift):.1e}"
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--images", type=int, default=60)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kinds", nargs="*", default=KINDS)
    args = parser.parse_args()
    for kind in args.kinds:
        run(kind, args.size, args.images, torch.device(args.device))


if __name__ == "__main__":
    main()
