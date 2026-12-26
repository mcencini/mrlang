# ruff: noqa: B023
"""WCRR's filters as they are, and with their weights in constant memory: the time of
each on 16 planes of 256^2, and how far the results are apart.

    python bench/wcrr_trial/run.py
"""

import ctypes
import pathlib
import time

import mrlang as mr
import torch
from mrlang._runtime import network_library

lib = ctypes.CDLL(str(pathlib.Path(__file__).parent / "trial.so"))
P, N, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
lib.trial.argtypes = [N, N, N, P, P, N, N, N, N, N, P, P, F, N]
lib.trial_weights.argtypes = [P, P]
old = network_library("cuda")

net = mr.nets.WCRR.pretrained().cuda()
tables = net._tables(True)
taps = torch.arange(27, dtype=torch.int32).view(3, 3, 3)
taps = torch.stack([taps if t is None else taps.rot90(-1, t) for t in net._turns])
flat = torch.cat([w.flatten() for w in tables[0]]).cpu()
taps = taps.contiguous()
assert not lib.trial_weights(flat.data_ptr(), taps.data_ptr())
widths = [2, 4, 8, 16, 8, 4, 2]
nz, ny, nx = 16, 256, 256
settings = torch.cat([torch.tensor([4.0, 1.0]), torch.full((16,), 20.0)]).cuda()


def timed(run, count=50):
    run()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / count


print("| filter | now, ms | T=2 | T=4 | T=8 | 1e12 op/s, now and best | apart |")
total = {}
for i, (cin, cout) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
    at = sum(w.numel() for w in tables[0][:i])
    a = torch.randn(nz + 2, ny, nx, cin, device="cuda") * 0.05
    want, made = (torch.zeros(nz, ny, nx, cout, device="cuda") for _ in range(2))
    middle = settings.data_ptr() if i == 2 else None
    shape = (ctypes.c_int64 * 5)(cin, cout, nz, ny, nx)
    apart, took = 0.0, {}
    for turn in range(4):
        w = tables[turn][i].data_ptr()
        stream = torch.cuda.current_stream().cuda_stream

        def now(w=w, a=a, want=want):
            old.mrlang_cuda_filter3(a.data_ptr(), want.data_ptr(), w, shape, middle, None, 1.0, 0, stream)  # fmt: skip # noqa: E501

        took[0] = min(took.get(0, 1.0), timed(now))
        for T in (2, 4, 8):

            def new(T=T, a=a, made=made, turn=turn):
                assert not lib.trial(cin, cout, T, a.data_ptr(), made.data_ptr(), at, turn, nz, ny, nx, middle, None, 1.0, 0)  # fmt: skip # noqa: E501

            took[T] = min(took.get(T, 1.0), timed(new))
            apart = max(apart, float((made - want).norm() / want.norm()))
    work = 54 * cin * cout * nz * ny * nx / 1e12
    for k, t in took.items():
        total[k] = total.get(k, 0.0) + t
    each = " | ".join(f"{1e3 * took[k]:.3f}" for k in (0, 2, 4, 8))
    print(f"| {cin} to {cout} | {each} | {work / took[0]:.1f}, {work / min(took.values()):.1f} | {apart:.1e} |")  # fmt: skip # noqa: E501
print("all:", {k: round(1e3 * t, 3) for k, t in total.items()})
