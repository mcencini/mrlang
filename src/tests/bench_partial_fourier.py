"""Ramp resampling and partial Fourier at EPI sizes: a case and a way a process.

    python src/tests/bench_partial_fourier.py                       # everything
    python src/tests/bench_partial_fourier.py --case col32 --way pocs
    python src/tests/bench_partial_fourier.py --device cuda --budget 8GiB

The matrices and acquired fractions are those of pulserver-experiments
(epi/cheap3d/cheap3d.py, epi/cheap2d/cheap2d.py), with twelve virtual coils.  A
time is that of one application or iteration, beside the peak memory: on a CPU
what the process grew by, on a card what PyTorch held at most.  What is in both
columns alike (maps, mask, data) is ``held_MiB``.
"""

import argparse
import contextlib
import json
import math
import statistics
import subprocess
import sys
import time

import torch

# matrix (z or bands, phase encodes, readout), Ry, Rz, acquired fraction
CASES = {
    "col32": ((32, 432, 496), 4, 2, 0.75),
    "lam3d": ((40, 270, 310), 3, 2, 0.75),
    "hcp": ((1, 156, 136), 2, 1, 7 / 8),
}
WAYS = (
    *("ramp", "bartorch-ramp", "ramp.H", "ramp-gridding-operator"),
    *("sense", "sense-phase", "pocs", "bartorch-pocs", "pocs-one-coil"),
    *("cg", "cg-phase", "homodyne", "bartorch-homodyne"),
)


def scene(shape, coils):
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n + 1)[:n] for n in shape), indexing="ij"
    )
    maps = torch.empty(coils, *shape, dtype=torch.complex64)
    for c in range(coils):
        a = 2 * math.pi * c / coils
        d = (x - 1.2 * math.cos(a)) ** 2 + (y - 1.2 * math.sin(a)) ** 2
        maps[c] = torch.polar(torch.exp(-0.9 * d), 1.5 * math.cos(a) * y + z)
    maps /= maps.abs().square().sum(0).sqrt()
    inside = (x / 0.8) ** 2 + (y / 0.7) ** 2 < 1
    image = inside * (1 + 0.4 * torch.cos(9 * x) * torch.sin(7 * y + 3 * z))
    return maps, image + 0j, torch.polar(torch.ones(shape), 0.8 * x + y * y)


def lattice(shape, ry, rz, fraction):
    nz, ny, _ = shape
    m = torch.zeros(nz, ny, 1)
    for y in range(ny - round(fraction * ny), ny):
        if (y - ny // 2) % ry == 0:
            shift = nz // 2 + (y - ny // 2) // ry
            m[(torch.arange(nz) - shift) % rz == 0, y] = 1
    return m


def memory(key):
    with open("/proc/self/status") as f:
        return next(int(r.split()[1]) for r in f if r.startswith(key)) / 1024


def timed(f, device, repeats, per=1):
    card = device.type == "cuda"
    wait = torch.cuda.synchronize if card else lambda: None
    if card:
        base = torch.cuda.memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
    else:
        with open("/proc/self/clear_refs", "w") as r:
            r.write("5")
        base = memory("VmRSS")
    times = []
    f()
    wait()
    while len(times) < repeats and sum(times) < 15:
        start = time.perf_counter()
        f()
        wait()
        times.append((time.perf_counter() - start) / per)
    peak = torch.cuda.max_memory_allocated() / 2**20 if card else memory("VmHWM")
    return {
        "ms": round(1e3 * statistics.median(times), 2),
        "added_MiB": round(peak - base),
        "held_MiB": round(base),
        "runs": len(times),
    }


def way(name, case, coils, device, repeats, iters):
    shape, ry, rz, fraction = CASES[case]
    n = shape[-1]
    if "ramp" in name:  # the lines of a frame, sampled twice as densely
        lines = int(lattice(shape, ry, rz, fraction).sum())
        taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.4, 2 * n))
        grid = (torch.arange(n) - n // 2) / n
        y = torch.randn(coils, lines, 2 * n, dtype=torch.complex64, device=device)
        if name == "bartorch-ramp":
            from bartorch.linop import RampResampling

            R = RampResampling(taken, grid, n)
            return timed(lambda: R.apply_readouts(y), device, repeats)
        import mrlang as mr

        R = mr.RampResampling(taken.to(device), grid.to(device), n, y.shape)
        if name == "ramp":
            return timed(lambda: R(y), device, repeats)
        if name == "ramp.H":
            y = R(y)
            return timed(lambda: R.H(y), device, repeats)
        S = mr.RampResampling(grid.to(device), taken.to(device), n, (coils, lines, n))
        y = R(y)
        return timed(lambda: S.N(y), device, repeats)
    maps, image, phase = (t.to(device) for t in scene(shape, coils))
    image = image * phase
    if name in ("sense", "sense-phase", "pocs", "cg", "cg-phase"):
        import mrlang as mr

        mask = lattice(shape, ry, rz, fraction).to(device)
        if name == "pocs":
            A, P = mr.Sense(maps, mask=mask), mr.RealImage(phase)
            b = A.H(A(image))
            F = P @ P.H
            return timed(
                lambda: mr.pocs(A.N, b, F, iters=iters), device, repeats, iters
            )
        A = mr.Sense(maps, mask=mask, phase=phase if "phase" in name else None)
        if name.startswith("cg"):
            b = A.H(A(image))
            run = lambda: mr.cg(A.N, b, iters=10, tol=0.0)  # noqa: E731
            return timed(run, device, repeats, 10)
        return timed(lambda: A.N(image), device, repeats)
    del maps
    mask = lattice(shape, 1, 1, fraction).to(device)
    axes = (0, 1, 2)
    data = torch.fft.fftshift(
        torch.fft.fftn(torch.fft.ifftshift(image), dim=axes, norm="ortho")
    )
    image = torch.fft.fftshift(
        torch.fft.ifftn(torch.fft.ifftshift(data * mask), dim=axes, norm="ortho")
    )
    del data
    if name.startswith("bartorch"):
        from bartorch import apps

        whole = mask.bool().expand(shape)
        if name == "bartorch-homodyne":
            run = lambda: apps.partial_fourier(image, whole)  # noqa: E731
            return timed(run, device, repeats)
        run = lambda: apps.partial_fourier(  # noqa: E731
            image, whole, method="pocs", phase=phase, maxiter=5
        )
        return timed(run, device, repeats, 5)
    import mrlang as mr
    from mrlang import tools

    if name == "homodyne":
        whole = mask.expand(shape)
        return timed(lambda: tools.homodyne(image, whole), device, repeats)
    A, P = mr.Sampling(mask, shape) @ mr.FFT(shape, axes=axes), mr.RealImage(phase)
    F = P @ P.H
    return timed(lambda: mr.pocs(A.N, image, F, iters=5), device, repeats, 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--way", choices=WAYS)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--budget", help="what mrlang may use, such as 8GiB")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20, help="sweeps of pocs")
    args = parser.parse_args()
    if args.case and args.way:
        limit = contextlib.nullcontext()
        if args.budget:
            import mrlang as mr

            limit = mr.memory(args.budget)
        with limit:
            got = way(
                *(args.way, args.case, args.coils, torch.device(args.device)),
                *(args.repeats, args.iters),
            )
        print(json.dumps({"case": args.case, "way": args.way, **got}))
        return
    for case in [args.case] if args.case else CASES:
        for name in [args.way] if args.way else WAYS:
            command = [sys.executable, __file__, "--case", case, "--way", name]
            command += ["--coils", str(args.coils), "--device", args.device]
            command += ["--repeats", str(args.repeats), "--iters", str(args.iters)]
            command += ["--budget", args.budget] if args.budget else []
            done = subprocess.run(command, capture_output=True, text=True)
            said = done.stdout.strip().split("\n")[-1]
            print(said if done.returncode == 0 else done.stderr[-400:], flush=True)


if __name__ == "__main__":
    main()
