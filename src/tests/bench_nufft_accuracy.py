# ruff: noqa: B023, E501, F821, UP038
"""What tolerance and grid oversampling buy: error against a tight transform,
time, and on CUDA the card memory the plans hold.

    python tests/bench_nufft_accuracy.py [cpu|cuda]
"""

import sys
import time

import mrlang as mr
import torch

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
cuda = device == "cuda"
torch.manual_seed(0)


def sync():
    if cuda:
        torch.cuda.synchronize()


def used():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def ms(f, reps=5):
    f()
    sync()
    s = time.perf_counter()
    for _ in range(reps):
        f()
    sync()
    return (time.perf_counter() - s) / reps * 1e3


for label, shape, m in (
    ("2-D, 8 x 256 x 256, 204800 samples", (8, 256, 256), 204800),
    ("3-D, 2 x 96^3, 400000 samples", (2, 96, 96, 96), 400000),
):
    ndim = len(shape) - 1
    traj = ((torch.rand(m, ndim) - 0.5) * shape[-1]).to(device)
    x = torch.randn(shape, dtype=torch.complex64, device=device)
    ref = mr.NUFFT(traj, shape, tolerance=1e-6, upsampling=2.0)
    yr = ref(x)
    hr = ref.H(yr)
    ref.release()
    print(label)
    for tol, up in ((1e-3, 1.25), (3e-4, 1.25), (1e-4, 1.25), (1e-3, 2.0), (1e-4, 2.0)):
        if cuda:
            sync()
            torch.cuda.empty_cache()
            before = used()
        A = mr.NUFFT(traj, shape, tolerance=tol, upsampling=up)
        y = A(x)
        h = A.H(yr)
        sync()
        held = f", plans hold {used() - before:.0f} MiB" if cuda else ""
        print(
            f"  tolerance {tol:g}, upsampling {up}: forward {ms(lambda: A(x)):.2f} ms (error {float((y - yr).norm() / yr.norm()):.1e}), "
            f"adjoint {ms(lambda: A.H(yr)):.2f} ms (error {float((h - hr).norm() / hr.norm()):.1e}){held}"
        )
        A.release()
        del A, y, h
