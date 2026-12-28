# ruff: noqa: B023, E402, E501, E731, F821, UP038
"""Trial of the CPU panel schedule against today's CPU kernels.

    c++ -O3 -march=native -ffast-math -fopenmp -std=c++17 -shared -fPIC \
        bench/panels/panel.cpp -o /tmp/panel.so
    cd src && OMP_WAIT_POLICY=passive PYTHONPATH=. python ../bench/panels/bench.py /tmp/panel.so

Results of 2026-12-23: docs/design/compiler-roadmap.md, "The CPU schedule".
"""

import ctypes
import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime
from mrlang._linop import Pad

rt = _runtime.runtime("cpu")
fft = ctypes.cast(rt.mrlang_cpu_fft_strided_f32, ctypes.c_void_p)
lib = ctypes.CDLL(sys.argv[1])


def best(f, n=5):
    f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


g = torch.Generator().manual_seed(0)
for coils, shape in [
    (4, (96, 96, 96)),
    (4, (64, 64, 64)),
    (8, (256, 256)),
    (8, (160, 160, 160)),
]:
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    for kind in ("cartesian", "zero-filled"):
        big = shape if kind == "cartesian" else tuple(2 * n for n in shape)
        Kt = torch.rand(big, generator=g)
        lead = (coils,)
        F = mr.FFT((*lead, *big), axes=tuple(range(1, 1 + len(shape))), centred=False)
        K = mr.Diagonal(Kt, (*lead, *big))
        C = mr.Coils(maps, shape)
        if kind == "cartesian":
            op = C.H @ F.H @ K @ F @ C
        else:
            Z = Pad((*lead, *shape), (*lead, *big), corner=True)
            op = C.H @ Z.H @ F.H @ K @ F @ Z @ C
        x = torch.randn(shape, dtype=torch.complex64, generator=g)
        y = torch.empty(shape, dtype=torch.complex64)
        n = (1,) * (3 - len(shape)) + tuple(shape)
        P = (1,) * (3 - len(big)) + tuple(big)
        for threads in (1, 4):
            torch.set_num_threads(threads)
            try:
                want = op(x)
                plain = best(lambda: op(x))
            except Exception:
                want = None
                plain = float("nan")
            call = lambda: lib.panel_normal(
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(maps.data_ptr()),
                ctypes.c_void_p(Kt.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                *(ctypes.c_int64(v) for v in (coils, *n, *P)),
                fft,
                ctypes.c_int(threads),
            )
            call()
            err = (
                float((y - want).norm() / want.norm())
                if want is not None
                else float("nan")
            )
            print(
                f"{kind:12s} {coils}x{shape} {threads} thr: plain {plain:8.2f} ms  panels {best(call):8.2f} ms  err {err:.1e}",
                flush=True,
            )
