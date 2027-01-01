"""A pose per shot at the size of a 3-shot 3-D EPI: a way a process.

    python src/tests/bench_motion.py [--way NAME] [--device cuda] [--budget MiB]

The matrix, the lattice and its three shots are col32 of pulserver-experiments
(epi/cheap3d/cheap3d.py, ``sampling`` and ``shot_masks``), the poses a nod and a
drift as there (``played_poses``).  Every line has the time of one normal operator,
one encoding and one adjoint, the memory each adds at its peak, and how far the
answers are from bartorch's.  On a card PyTorch's peak and what the card holds in
all at the end, transforms' work areas included.
"""

import argparse
import errno
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time

import torch
from card_memory import Taken

SHAPE, SHOTS = (32, 432, 496), 3
VOXEL = (0.8, 0.5, 0.5)
WAYS = ("bartorch", "mrlang", "cartesian", "mrlang-object", "bartorch-object")


def shots(shape=SHAPE, ry=4, rz=2, pf=0.75, count=SHOTS):
    nz, ny, _ = shape
    masks = torch.zeros(count, nz, ny, dtype=torch.bool)
    lines = [y for y in range(ny - round(pf * ny), ny) if (y - ny // 2) % ry == 0]
    for i, y in enumerate(lines):
        start = nz // 2 + (y - ny // 2) // ry
        masks[i % count, (torch.arange(nz) - start) % rz == 0, y] = True
    return masks


def poses(degrees=2.0, shift=1.0, count=SHOTS, oblique=False):
    turns, shifts = [], []
    for s in range(count):
        f = 0.8 + 0.2 * s / max(count - 1, 1)
        w = torch.tensor([0.4, 1.0, -0.6] if oblique else [0.0, 1.0, 0.0])
        w = w.double() * math.radians(degrees * f)
        x, y, z = w.tolist()
        generator = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]]).double()
        turns.append(torch.linalg.matrix_exp(generator))
        shifts.append(torch.tensor([shift * f, 0.0, 0.5 * shift * f]).double())
    return torch.stack(turns), torch.stack(shifts)


def scene(shape, coils):
    """Smooth maps and an object, a coil at a time."""
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n + 1)[:n] for n in shape), indexing="ij"
    )
    maps = torch.empty(coils, *shape, dtype=torch.complex64)
    for c in range(coils):
        a = 2 * math.pi * c / coils
        d = (x - 1.2 * math.cos(a)) ** 2 + (y - 1.2 * math.sin(a)) ** 2
        d += (z - 0.8 * (-1) ** c) ** 2
        phase = 1.5 * (math.cos(a) * y - math.sin(a) * x) + z
        maps[c] = torch.polar(torch.exp(-0.9 * d), phase) / math.sqrt(coils)
    inside = (x / 0.8) ** 2 + (y / 0.7) ** 2 < 1
    image = inside * (1 + 0.4 * torch.cos(9 * x) * torch.sin(7 * y + 3 * z))
    return maps, image.to(torch.complex64)


def memory(key):
    with open("/proc/self/status") as f:
        return next(int(r.split()[1]) for r in f if r.startswith(key)) / 1024


def start_cpu_peak():
    """A read-only procfs has no resettable peak. Return no measurement
    instead of attributing the lifetime high-water mark to this case."""
    try:
        with open("/proc/self/clear_refs", "w") as clear:
            clear.write("5")
    except OSError as error:
        if error.errno in (errno.EROFS, errno.EPERM, errno.EACCES):
            return None
        raise
    return memory("VmRSS")


def measured(f, device, repeats):
    f()
    if device == "cuda":
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
    else:
        base = start_cpu_peak()
    out = f()
    if device == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**20
    else:
        peak = memory("VmHWM")
    del out
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return {
        "ms": round(1e3 * statistics.median(times), 1),
        "added MiB": None if base is None else round(peak - base),
    }


def one(args):
    device = args.device
    if args.free:  # the card is as full as one with so much memory
        free = torch.cuda.mem_get_info()[0] - args.free * 2**20
        ballast = Taken(free)  # noqa: F841
    maps, image = scene(SHAPE, args.coils)
    maps, image = maps.to(device), image.to(device)
    held = maps.numel() * maps.element_size()
    if args.kernels:
        from mrlang._coils import coil_kernels

        maps = torch.cat([coil_kernels(m[None], args.kernels) for m in maps])
        held = maps.numel() * maps.element_size()
    masks, (turns, shifts) = shots(), poses(oblique=args.oblique)
    if args.rest:
        turns = shifts = None
    frame = "object" if "object" in args.way else "scanner"
    start = time.perf_counter()
    if args.way.startswith("bartorch"):
        import bartorch as bt

        if hasattr(bt.linop, "ShotSense"):
            E = bt.linop.ShotSense(maps, masks, VOXEL, coil_frame=frame)
        else:  # to 0.0.55 or later: coils that stay
            assert frame == "scanner"
            from bartorch.tools._motion import ShotSense

            E = ShotSense(maps, masks, VOXEL)
        A = E.posed(turns, shifts)
        normal, adjoint = A.normal, A.H
    else:
        import mrlang as mr

        if args.budget:
            limit = mr.memory(args.budget * 2**20)  # ends when it is dropped
            limit.__enter__()
        if args.way == "cartesian":
            A = mr.Sense(maps, mask=masks[0, :, :, None].float().to(device))
        else:
            more = {"kernels": True, "image_shape": SHAPE} if args.kernels else {}
            E = mr.ShotSense(maps, masks, VOXEL, coil_frame=frame, **more)
            A = E.posed(turns, shifts)
        normal, adjoint = A.N, A.H
    out = {"way": args.way, "maps MiB": round(held / 2**20, 1)}
    out |= {"made s": round(time.perf_counter() - start, 2)}
    y = A(image)
    out["normal"] = measured(lambda: normal(image), device, args.repeats)
    out["forward"] = measured(lambda: A(image), device, args.repeats)
    out["adjoint"] = measured(lambda: adjoint(y), device, args.repeats)
    answers = [t.cpu() for t in (normal(image), y[::4], adjoint(y))]
    if args.answers and args.way.startswith("bartorch"):
        torch.save(answers, args.answers + frame)
    elif args.answers and args.way != "cartesian":
        theirs = torch.load(args.answers + frame)
        out["difference"] = [
            float(f"{float((a - b).norm() / b.norm()):.1e}")
            for a, b in zip(answers, theirs, strict=True)
        ]
    if device == "cuda":  # with cuFFT's work areas and PyTorch's cache
        free, total = torch.cuda.mem_get_info()
        out["whole card MiB"] = round((total - free) / 2**20)  # ballast included
    print(json.dumps(out), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--way", choices=WAYS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget", type=int, default=0, help="MiB")
    parser.add_argument("--free", type=int, default=0, help="MiB left on the card")
    parser.add_argument("--rest", action="store_true", help="no motion")
    parser.add_argument("--oblique", action="store_true", help="about all three axes")
    parser.add_argument("--kernels", type=int, default=0, help="coil maps as kernels")
    parser.add_argument("--answers", help="where answers to compare are kept")
    args = parser.parse_args()
    if args.way:
        return one(args)
    with tempfile.TemporaryDirectory() as room:
        for way in ("bartorch", "mrlang", "bartorch-object", "mrlang-object"):
            command = [sys.executable, *sys.argv, "--way", way]
            subprocess.run([*command, "--answers", f"{room}/a"], check=False)


if __name__ == "__main__":
    main()
