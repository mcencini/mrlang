# ruff: noqa: E402
"""Where a non-uniform FFT on a card spends its time, stage by stage, and what
other ways of making it take, each with its peak memory.

    python src/tests/bench_nufft_stages.py [case=spirals|radial] [n=256|192]
        [ways=default,passes,...] [card=8G] [reps=10] [exact=0]
        [tolerance=1e-3,5e-4,1e-4]

``case=spirals`` is the encoding of bench/gridded_normal.py: 6 coils as k-space
kernels of 24, rank 4, 500 frames of 6 spirals of 1678 samples.
``case=radial`` is a kooshball of ``n^2 / 4`` spokes of ``2 n`` samples, 6 coils and no
basis.  A forward or adjoint is then 24 or 6 transforms, a coil at a time.

Ways, all at the same tolerance:
    default    spreading in fixed point, the image's side as cuFFT's callbacks
    passes     the image's side as passes beside the transform
    method1, method2, method3    callbacks, spreading by cuFINUFFT's gpu_method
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
n = int(given.get("n", 256 if case == "spirals" else 192))
sys.argv = ["x", "cuda", "case=delics", f"turns={2.7 / 256 * n}"]

import bench_tolerance as B
import mrlang as mr
import torch
from card_memory import peak
from mrlang import _stream
from mrlang._runtime import nufft_library

SPREADER, CALLBACKS, BIN, PER, TIMED, THREADS = range(6)
WAYS = {
    "default": {},
    "passes": {CALLBACKS: 0},
    "method1": {SPREADER: 1},
    "method2": {SPREADER: 2},
    "method3": {SPREADER: 3},
    "before": {SPREADER: 2, CALLBACKS: 0},
    **{f"bin{b}": {BIN: b} for b in (6, 8, 10, 14, 16)},
    **{f"per{k}": {PER: k} for k in (256, 512, 2048, 4096)},
    **{f"threads{k}": {THREADS: k} for k in (128, 512, 1024)},
}


def encoding(**how):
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
        ballast = torch.empty(left, dtype=torch.uint8, device="cuda")  # noqa: F841
    if first:
        print(f"{torch.cuda.get_device_name()}, {case} {n}^3, {A.samples} samples")
        print(E.plan("cuda"))
    print(f"tolerance {tolerance:.0e}, upsampling {A.upsampling}")
    print("| way | direction | whole ms | image | FFT | samples | peak MiB | error |")
    ways = given.get("ways", ",".join(WAYS)).split(",") if tune else ["library"]
    for way in ways:
        for which, value in enumerate((0, 1, 0, 0, 0, 0)):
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


main()
