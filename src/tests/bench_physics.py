# ruff: noqa: B008, E402, E501
"""What each physical effect costs: a fingerprinting train of 500 pulses on
five temporal coefficients, signal and T1, T2 derivatives.

    python tests/bench_physics.py [cpu|cuda] [voxels per side] [cases]
"""

import sys

import mrlang as mr
import torch
from timing import ms

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
cuda = device.type == "cuda"
side = int(sys.argv[2]) if len(sys.argv) > 2 else (256 if cuda else 64)


g = torch.Generator().manual_seed(0)
shape = (side, side)


def between(a, b):
    return (a + (b - a) * torch.rand(shape, generator=g)).to(device)


T1, T2 = between(300, 3000), between(20, 300)
flips = 60 * torch.rand(500, generator=g)
bounds = {"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
geometry = dict(crusher_dephasing_rad=12.566, voxel_size_m=1e-3)
spoil = (torch.arange(500.0) ** 2 * 58.5) % 360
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
    "16 orders": (dict(states=16), {}),
    "24 orders": (dict(states=24), {}),
    "40 orders": (dict(states=40), {}),
    "64 orders": (dict(states=64), {}),
    "RF spoiled": (dict(phases=spoil), {}),
    "RF spoiled, 24 orders": (dict(phases=spoil, states=24), {}),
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
only = sys.argv[3:]  # words of the cases wanted
for title, (options, known) in cases.items():
    if only and not any(word in title for word in only):
        continue
    sequence = mr.MRF(flips, 12.0, TI=20.0, **options)
    M = sequence.operator(
        shape, "T1", "T2", known=known, bounds=bounds, basis=basis.to(device)
    )
    x = M.initial(1.0, T1=T1, T2=T2)
    print(
        f"{title:24s} signal {ms(lambda M=M, x=x: M(x), device)}   derivatives {ms(lambda M=M, x=x: M.linearize(x), device)}",
        flush=True,
    )
