# ruff: noqa: E402
"""Where a non-uniform FFT on a card spends its time, stage by stage, and what
other ways of making it take, each with its peak memory.

    python src/tests/bench_nufft_stages.py [case=spirals|radial|plane] [n=256|192|320]
        [ways=default,passes,...] [card=8G] [reps=10] [exact=0]
        [tolerance=1e-3,5e-4,1e-4]

``case=spirals`` is the encoding of bench/gridded_normal.py: 6 coils as k-space
kernels of 24, rank 4, 500 frames of 6 spirals of 1678 samples.
``case=radial`` is a kooshball of ``n^2 / 4`` spokes of ``2 n`` samples, 6 coils and no
basis.  A forward or adjoint is then 24 or 6 transforms, a coil at a time.
``case=plane`` is one slice: 32 coils, rank 4, 500 frames of 2 golden-angle spokes
of ``2 n`` samples.

Ways, all at the same tolerance:
    default    spreading in fixed point, the transform by our own passes with the
               image's side in them (nufft_lines.cuh), where those take the grid
    cufft      cuFFT's transform, the image's side as its callbacks
    three      the default held to three trips over the grid (not nufft_trips.cuh)
    passes     cuFFT's, the image's side as passes beside it
    method1, method2, method3    the default, spreading by cuFINUFFT's gpu_method
    before     method 2 (its own choice) and passes
    bin8, bin10, bin14, bin16    other edges of the blocks spread at once
    per512, per2048    other numbers of samples for a block of threads
    threads512, threads1024    other numbers of threads in a block
    bin8+per4096+threads512    several of these at once
``stages`` are measured apart from ``whole``, with a wait after each.  ``cg`` is
five steps of conjugate gradients on the normal operator.  The error is against a
tolerance of 1e-6 with an upsampling of 2.  With libraries from before this file
was added only ``whole`` and the peaks are printed.
"""

import ctypes
import gc
import math
import sys
import time

given = dict(a.split("=", 1) for a in sys.argv[1:])
case = given.get("case", "spirals")
n = int(given.get("n", {"spirals": 256, "radial": 192, "plane": 320}[case]))
sys.argv = ["x", "cuda", "case=delics", f"turns={2.7 / 256 * n}"]

import bench_tolerance as B
import mrlang as mr
import torch
from card_memory import Taken, peak
from mrlang import _stream
from mrlang._runtime import nufft_library

SPREADER, CALLBACKS, BIN, PER, TIMED, THREADS, LINES = range(7)
WAYS = {
    "default": {},
    "cufft": {LINES: 0},
    "passes": {CALLBACKS: 0},
    "three": {LINES: 2},
    "method1": {SPREADER: 1},
    "method2": {SPREADER: 2},
    "method3": {SPREADER: 3},
    "before": {SPREADER: 2, CALLBACKS: 0},
    **{f"bin{b}": {BIN: b} for b in (6, 8, 10, 14, 16)},
    **{f"per{k}": {PER: k} for k in (256, 512, 2048, 4096)},
    **{f"threads{k}": {THREADS: k} for k in (128, 512, 1024)},
}


def plane(**how):
    frames, coils = 500, 32
    g = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n)] * 2, indexing="ij"))
    turn = torch.arange(coils) * 2 * math.pi / coils
    at = 0.9 * torch.stack([turn.cos(), turn.sin()], -1)
    far = ((g[None] - at[:, :, None, None]) ** 2).sum(1)
    maps = torch.polar((-far / 1.5).exp(), g[0] * turn.cos()[:, None, None] + g[1])
    maps /= maps.abs().square().sum(0).sqrt()
    a = torch.arange(2 * frames) * math.pi * (math.sqrt(5) - 1) / 2
    k = (torch.arange(2 * n) - n) / 2
    traj = torch.stack([a.cos(), a.sin()], -1)[:, None] * k[:, None]
    traj = traj.reshape(frames, 4 * n, 2)
    t = torch.arange(1, frames + 1) / frames * 1.5
    signals = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
    basis = torch.linalg.svd(signals, full_matrices=False)[2][:4].contiguous()
    inside = [(g.square().sum(0) < s**2) for s in (0.8, 0.5, 0.3, 0.15)]
    x = torch.stack(inside).to(torch.complex64)
    A = mr.NUFFT(
        traj.to("cuda"), (coils, *x.shape), basis=basis.to("cuda"), toeplitz=False,
        weights=(traj.norm(dim=-1) / (n / 2)).clamp(1 / n, 1.0).to("cuda"), **how,
    )  # fmt: skip
    return A, A @ mr.Coils(maps.to("cuda"), x.shape), x


def encoding(**how):
    if case == "plane":
        return plane(**how)
    B.n = n
    maps, traj, basis, weights, x = B.problem()
    if case == "radial":
        spokes, golden = n * n // 4, math.pi * (3 - math.sqrt(5))
        i = torch.arange(spokes) + 0.5
        z, a = 1 - 2 * i / spokes, i * golden
        r = (1 - z**2).sqrt()
        d = torch.stack([r * a.cos(), r * a.sin(), z], -1)
        k = (torch.arange(2 * n) - n) / 2
        traj, basis, x = d[:, None] * k[:, None], None, x[0]
        weights = (traj.norm(dim=-1) / (n / 2)).clamp(1 / n, 1.0)
    else:
        basis = basis.to("cuda")
    kernels = mr.coil_kernels(maps, 24).to("cuda")
    C = mr.CoilKernels(kernels, x.shape)
    shape = (B.coils, *x.shape)
    A = mr.NUFFT(
        traj.to("cuda").contiguous(), shape, weights=weights.to("cuda"),
        basis=basis, toeplitz=False, **how,
    )  # fmt: skip
    return A, A @ C, x


def timed(f, reps):
    f()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
        del out
    return 1e3 * best


def main():
    tolerances = [float(t) for t in given.get("tolerance", "1e-3").split(",")]
    exact = {}
    for i, tolerance in enumerate(tolerances):
        table(tolerance, exact, i == 0)
        # Else what the next one keeps lies in blocks that this one freed, which
        # then cannot be given back, and its peaks come out too small.
        gc.collect()
        torch.cuda.empty_cache()


def table(tolerance, exact, first):
    reps = int(given.get("reps", 10))
    A, E, x = encoding(tolerance=tolerance)
    x = x.to("cuda")
    lib = nufft_library("cuda")
    tune = getattr(lib, "mrlang_cuda_nufft_tune", None)
    y = E(x)
    if given.get("exact", "1") != "0" and not exact:
        T, F, _ = encoding(tolerance=1e-6, upsampling=2.0)
        exact["y"] = y  # the same samples for every tolerance
        exact.update(forward=F(x).cpu(), adjoint=F.H(y).cpu())
        T.release()
        del T, F
    y = exact.get("y", y)
    b = E.H(y)
    torch.cuda.empty_cache()
    if "card" in given:
        left = torch.cuda.mem_get_info()[0] - _stream._bytes(given["card"])
        ballast = Taken(left)  # noqa: F841
    if first:
        print(f"{torch.cuda.get_device_name()}, {case} {n}^3, {A.samples} samples")
        print(E.plan("cuda"))
    print(f"tolerance {tolerance:.0e}, upsampling {A.upsampling}")
    print("| way | direction | whole ms | image | FFT | samples | peak MiB | error |")
    ways = given.get("ways", ",".join(WAYS)).split(",") if tune else ["library"]
    for way in ways:
        for which, value in enumerate((0, 1, 0, 0, 0, 0, 1)):
            for part in way.split("+") if tune else ():
                value = WAYS[part].get(which, value)
            if tune:
                tune(which, value)
        A.release()  # the order of the samples depends on the way
        runs = {
            "forward": lambda: E(x),
            "adjoint": lambda: E.H(y),
            "normal": lambda: E.N(x),
            "cg": lambda: mr.cg(E.N, b, iters=5),
        }
        for name, f in runs.items():
            whole = timed(f, reps)
            stages = ""
            if tune:
                ms = (ctypes.c_double * 3)()
                tune(TIMED, 1)
                lib.mrlang_cuda_nufft_stages(ms)
                for _ in range(3):
                    f()
                lib.mrlang_cuda_nufft_stages(ms)
                tune(TIMED, 0)
                stages = " | ".join(f"{t / 3:.1f}" for t in ms)
            # From nothing: with the plan, its sorting and what it holds.
            A.release()
            top = peak(f)[1]
            off = B.off(f().cpu(), exact[name]) if name in exact else float("nan")
            print(
                f"| {way} | {name} | {whole:.1f} | {stages} | {top:.0f} | {off:.2e} |",
                flush=True,
            )
    A.release()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    held = torch.cuda.mem_get_info()[0]
    E(x)
    E.H(y)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    held -= torch.cuda.mem_get_info()[0]
    print(f"held between transforms: {held / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
