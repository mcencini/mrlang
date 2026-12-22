# ruff: noqa: B023, E501, F821
"""Gradients by the sequence: 500 flip angles of a fingerprinting train.

    python tests/bench_design.py [cpu|cuda] [voxels]
"""

import sys

import mrlang as mr
import torch
from timing import ms

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
voxels = (
    int(sys.argv[2])
    if len(sys.argv) > 2
    else (65536 if device.type == "cuda" else 4096)
)
g = torch.Generator().manual_seed(0)
T1 = (300 + 2700 * torch.rand(voxels, generator=g)).to(device)
T2 = (20 + 280 * torch.rand(voxels, generator=g)).to(device)
B0 = (100 * torch.rand(voxels, generator=g) - 50).to(device)
flips = (60 * torch.rand(500, generator=g)).requires_grad_()
print(f"\n{device.type}, {voxels} voxels, 500 pulses, 10 orders")
for title, more in {"T1, T2": {}, "T1, T2, B0": {"B0": B0}}.items():
    s = mr.MRF(flips, 12.0, TI=20.0)
    with torch.no_grad():
        print(f"{title}: signal              ", ms(lambda: s(T1, T2, **more), device))
    y = s(T1, T2, **more)
    v = torch.randn_like(y)
    print(
        f"{title}: its gradient        ",
        ms(lambda: torch.autograd.grad(y, flips, v, retain_graph=True), device),
    )
    J = s.derivatives("T1", "T2", T1=T1, T2=T2, **more)
    w = torch.randn_like(J)
    print(
        f"{title}: of d/dT1 and d/dT2  ",
        ms(lambda: torch.autograd.grad(J, flips, w, retain_graph=True), device),
    )
    del y, v, J, w
