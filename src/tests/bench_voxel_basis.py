"""Time and memory of the normal operator with a field over echo times, beside a basis.

    python src/tests/bench_voxel_basis.py cpu|cuda [case]

``shared basis``: a matrix a voxel in front of an encoding with a few images more
(_voxel_basis.py).  ``before``: what the same product was without it, segments of the
field or an encoding for every frame.  ``no field``: the encoding alone, which is wrong
off resonance.  Memory is what the first application takes at its peak beside maps,
field and image, what the operator keeps included; time is that of one application after
it.
"""

import ctypes
import math
import sys
import time

import mrlang as mr
import torch
from mrlang import _voxel_basis

kind = sys.argv[1] if len(sys.argv) > 1 else "cpu"
only = sys.argv[2] if len(sys.argv) > 2 else ""
cuda = kind == "cuda"
#: Image, coils, echoes, coefficients, kind of sampling; seconds between echoes and Hz.
CASES = {
    "spokes 2-D": ((256, 256), 8, 48, 4, "spokes", 1e-3, 100.0),
    "lines 2-D": ((256, 256), 8, 48, 4, "lines", 1e-3, 100.0),
    "samples 3-D": ((128, 160, 160), 8, 48, 4, "places", 1e-3, 100.0),
    "samples 3-D, 8 echoes": ((128, 160, 160), 8, 8, 3, "places", 3e-3, 100.0),
}


def memory(start=False) -> float:
    """MiB at the peak since the last ``start``, or now."""
    if cuda:
        torch.cuda.synchronize()
        if start:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            return torch.cuda.memory_allocated() / 2**20
        return torch.cuda.max_memory_allocated() / 2**20
    if start:
        ctypes.CDLL(None).malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    with open("/proc/self/status") as f:
        row = next(line for line in f if line.startswith("VmHWM"))
    return int(row.split()[1]) / 1024


def encoding(maps, size, frames, how, basis):
    g = torch.Generator().manual_seed(0)
    if how == "spokes":
        angle = 2.39996 * torch.arange(frames * 8).view(frames, 8, 1)
        radius = torch.arange(512) / 2 - 128
        traj = torch.stack([radius * angle.sin(), radius * angle.cos()], -1)
        return mr.Sense(maps, traj=traj.to(kind), basis=basis)
    if how == "lines":
        mask = (torch.rand(frames, size[0], 1, generator=g) < 0.25).float()
        return mr.Sense(maps, mask=mask.to(kind), basis=basis)
    count = math.prod(size) // 2 // frames
    places = torch.randint(
        0, math.prod(size), (frames, count), generator=g, dtype=torch.int32
    )
    return mr.Sense(maps, places=places.to(kind), basis=basis)


def timed(name, make, x):
    before = memory(start=True)
    began = time.perf_counter()
    A = make()
    y = A.N(x)
    if cuda:
        torch.cuda.synchronize()
    first, peak = time.perf_counter() - began, memory() - before
    each = []
    for _ in range(3 if first < 5 else 1):
        began = time.perf_counter()
        y = A.N(x)
        if cuda:
            torch.cuda.synchronize()
        each.append(time.perf_counter() - began)
    took = 1e3 * sorted(each)[len(each) // 2]
    print(f"  {name:14s} {took:9.1f} ms {peak:9.1f} MiB   first {first:.2f} s")
    return y, A


for name, (size, coils, frames, K, how, between, width) in CASES.items():
    if only and only != name:
        continue
    g = torch.Generator().manual_seed(1)
    t = between * torch.arange(1, frames + 1)
    decays = torch.exp(-t * torch.linspace(5, 100, 100)[:, None])
    basis = torch.linalg.svd(decays, full_matrices=False)[2][:K].contiguous().to(kind)
    axes = [torch.linspace(-1, 1, n) for n in size]
    r = torch.meshgrid(*axes, indexing="ij")
    field = width * torch.exp(-sum(a**2 for a in r) / 0.3) - 0.3 * width * r[0]
    maps = torch.stack(
        [
            torch.exp(-((r[-1] - math.cos(a)) ** 2) - (r[-2] - math.sin(a)) ** 2)
            * torch.exp(1j * (a * r[-1]))
            for a in torch.arange(coils) * 2 * math.pi / coils
        ]
    )
    maps, field = maps.to(kind), field.to(kind)
    x = torch.randn(K, *size, dtype=torch.complex64, generator=g).to(kind)
    print(f"{name}: {size}, {coils} coils, {frames} echoes, K {K}", flush=True)
    E = encoding(maps, size, frames, how, basis)
    times = t.view(frames, *(1,) * (len(E.oshape) - 2)).to(kind)
    _, plain = timed("no field", lambda E=E: E, x)
    del plain
    made = lambda E=E, f=field, t=times: mr.FieldCorrected(E, f, t)  # noqa: E731
    y, A = timed("shared basis", made, x)
    print(f"  {A._factors()[-1].oshape[0]} images in the shared basis")
    del A
    whole = _voxel_basis.of_field
    _voxel_basis.of_field = lambda *_: None
    z, A = timed("before", made, x)
    _voxel_basis.of_field = whole
    print(f"  difference {float((y - z).norm() / z.norm()):.1e}", flush=True)
    del A, y, z
