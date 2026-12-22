# ruff: noqa: B008, E402, E501
"""Where the time of several pools goes: making the intervals' operators, or
the kernel.

    python tests/bench_pools.py [cpu|cuda] [voxels per side]
"""

import collections
import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _epg

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
cuda = device.type == "cuda"
side = int(sys.argv[2]) if len(sys.argv) > 2 else (256 if cuda else 64)
spent = collections.defaultdict(float)


def sync():
    if cuda:
        torch.cuda.synchronize()


def timed(name):
    inner = getattr(_epg, name)

    def run(*args, **kwargs):
        sync()
        start = time.perf_counter()
        out = inner(*args, **kwargs)
        sync()
        spent[name] += time.perf_counter() - start
        return out

    setattr(_epg, name, run)


for name in ("operators", "absorption", "_launch"):
    timed(name)

g = torch.Generator().manual_seed(0)


def between(a, b):
    return (a + (b - a) * torch.rand(side * side, generator=g)).to(device)


T1, T2 = between(300, 3000), between(20, 300)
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
flips = 60 * torch.rand(500, generator=g)
basis = torch.linalg.qr(torch.randn(500, 5, dtype=torch.complex64, generator=g))[0].mT
sequence = mr.MRF(flips, 12.0, TI=20.0, shape=mr.PulseShape.sinc(1.0))
print(
    f"{torch.cuda.get_device_name() if cuda else mr.cpu_level()}, {side} x {side}, ms"
)
for title, known in {
    "bound pool": bound,
    "second pool": second,
    "both": {**second, **bound},
}.items():
    M = sequence.operator(
        (side * side,), "T1", "T2", known=known, basis=basis.to(device)
    )
    x = M.initial(1.0, T1=T1, T2=T2)
    for what, call in (("signal", M), ("derivatives", M.linearize)):
        call(x)
        rows = []
        for _ in range(5):
            spent.clear()
            sync()
            start = time.perf_counter()
            call(x)
            sync()
            rows.append({"all": time.perf_counter() - start, **spent})
        parts = "  ".join(
            f"{k} {1e3 * statistics.median(r[k] for r in rows):.1f}" for k in rows[0]
        )
        print(f"{title:12s} {what:12s} {parts}", flush=True)
