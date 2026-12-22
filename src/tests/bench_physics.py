# ruff: noqa: B008, E402, E501
"""What each physical effect costs: a fingerprinting train of 500 pulses on
five temporal coefficients, signal and T1, T2 derivatives.

    python tests/bench_physics.py [cpu|cuda] [voxels per side]
"""

import sys
import time

import mrlang as mr
import torch

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
cuda = device.type == "cuda"
side = int(sys.argv[2]) if len(sys.argv) > 2 else (256 if cuda else 64)


def ms(f, repeats=5):
    """Median and range after a warm-up, and the peak of PyTorch's memory."""
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    f(), f(), sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        f(), sync()
        times.append(1e3 * (time.perf_counter() - t))
    times.sort()
    peak = (
        f", {(torch.cuda.max_memory_allocated() - base) / 2**20:.1f} MiB"
        if cuda
        else ""
    )
    return f"{times[repeats // 2]:8.2f} ms ({times[0]:.2f}-{times[-1]:.2f}){peak}"


g = torch.Generator().manual_seed(0)
shape = (side, side)


def between(a, b):
    return (a + (b - a) * torch.rand(shape, generator=g)).to(device)


T1, T2 = between(300, 3000), between(20, 300)
flips = 60 * torch.rand(500, generator=g)
bounds = {"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
geometry = dict(crusher_dephasing_rad=12.566, voxel_size_m=1e-3)
sinc = mr.PulseShape.sinc(1.0)
bound = {
    "bound_fraction": between(0.05, 0.2),
    "bound_exchange": between(2, 6),
    "bound_T1": between(600, 900),
}
second = {
    "poolB_fraction": between(0.05, 0.25),
    "poolB_exchange": between(4, 12),
    "poolB_T1": between(300, 500),
    "poolB_T2": between(10, 25),
    "poolB_shift": between(-10, 20),
}
cases = {
    "plain, 10 orders": ({}, {}),
    "24 orders": (dict(states=24), {}),
    "40 orders": (dict(states=40), {}),
    "64 orders": (dict(states=64), {}),
    "B1": ({}, dict(B1=between(0.7, 1.2))),
    "B1, B0": ({}, dict(B1=between(0.7, 1.2), B0=between(-50, 50))),
    "diffusion": (geometry, dict(D=between(0.5, 3))),
    "slice, 11 positions": (
        dict(shape=sinc, slice_samples=11),
        dict(B1=between(0.7, 1.2)),
    ),
    "bound pool": (dict(shape=sinc), bound),
    "second pool": (dict(shape=sinc), second),
    "second and bound pool": (dict(shape=sinc), {**second, **bound}),
    "steady state": (dict(repetitions="auto"), {}),
}
print(f"{torch.cuda.get_device_name() if cuda else mr.cpu_level()}, {side} x {side}")
basis = torch.linalg.qr(torch.randn(500, 5, dtype=torch.complex64, generator=g))[0].mT
for title, (options, known) in cases.items():
    sequence = mr.MRF(flips, 12.0, TI=20.0, **options)
    M = sequence.operator(
        shape, "T1", "T2", known=known, bounds=bounds, basis=basis.to(device)
    )
    x = M.initial(1.0, T1=T1, T2=T2)
    print(
        f"{title:24s} signal {ms(lambda M=M, x=x: M(x))}   derivatives {ms(lambda M=M, x=x: M.linearize(x))}",
        flush=True,
    )
