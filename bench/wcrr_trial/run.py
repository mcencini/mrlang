# ruff: noqa: B023
"""WCRR's filters and the gradients of their weights as they are and as in trial.cu: the
time of each on 16 planes of 256^2, and how far the results are apart.

    python bench/wcrr_trial/run.py
"""

import ctypes
import itertools
import pathlib
import time

import mrlang as mr
import torch
from mrlang._runtime import network_library

lib = ctypes.CDLL(str(pathlib.Path(__file__).parent / "trial.so"))
P, N = ctypes.c_void_p, ctypes.c_int
lib.trial.argtypes = [N] * 5 + [P] * 3 + [N] * 5 + [P]
lib.trial_gradient.argtypes = [N] * 3 + [P] * 2 + [N] * 3 + [P] * 2 + [N]
lib.trial_weights.argtypes = [P, P]
old = network_library("cuda")

net = mr.nets.WCRR.pretrained().cuda()
tables = net._tables(True)
taps = torch.arange(27, dtype=torch.int32).view(3, 3, 3)
taps = [taps if t is None else taps.rot90(-1, t) for t in net._turns]
taps = torch.stack(taps).contiguous()
flat = torch.cat([w.flatten() for w in tables[0]]).cpu()
assert not lib.trial_weights(flat.data_ptr(), taps.data_ptr())
widths = [2, 4, 8, 16, 8, 4, 2]
nz, ny, nx = 16, 256, 256
settings = torch.cat([torch.tensor([4.0, 1.0]), torch.full((16,), 20.0)]).cuda()
stream = torch.cuda.current_stream().cuda_stream


def timed(run, count=30):
    run()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        run()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / count


def apart(a, b):
    return float((a - b).norm() / b.norm())


def rows(a):
    """The channels as the new kernels have them, four at a time after each other."""
    if a.shape[-1] < 8:
        return a
    return a.unflatten(-1, (-1, 4)).movedim(-2, 2).contiguous()


kinds = list(itertools.product((3, 4, 5, 6, 7, 8), (1,), (0, 1)))
print("ms; T rows a thread, c: weights in constant memory, r: rolled")
print(
    "| filter | now |", " | ".join(f"{t}{'c' * c}{'r' * r}" for t, c, r in kinds), "|"
)
best = [0.0, 0.0]
for i, (cin, cout) in enumerate(itertools.pairwise(widths)):
    at = sum(w.numel() for w in tables[0][:i])
    a = torch.randn(nz + 2, ny, nx, cin, device="cuda") * 0.05
    want, made = (torch.zeros(nz, ny, nx, cout, device="cuda") for _ in range(2))
    c = rows(a)
    middle = settings.data_ptr() if i == 2 else None
    shape = (ctypes.c_int64 * 5)(cin, cout, nz, ny, nx)
    turn, far = 1, 0.0
    w = tables[turn][i].data_ptr()
    ends = a.data_ptr(), want.data_ptr(), w, shape, middle, None, 1.0, 0, stream
    row = [timed(lambda: old.mrlang_cuda_filter3(*ends))]
    for T, fixed, rolled in kinds:
        call = cin, cout, T, fixed, rolled, c.data_ptr(), made.data_ptr(), w, at, turn, nz, ny, nx, middle  # fmt: skip # noqa: E501
        made.zero_()
        row.append(timed(lambda: lib.trial(*call)))
        far = max(far, apart(made.view_as(rows(want)), rows(want)))
    best[0], best[1] = best[0] + row[0], best[1] + min(row)
    print(f"| {cin} to {cout} |", " | ".join(f"{t:.3f}" for t in row), f"| {far:.0e}")
print(f"all: {best[0]:.2f}, {best[1]:.2f}")

print("gradients of the weights, ms: voxels at a time x blocks")
kinds = list(itertools.product((5, 6, 7, 8, 12), (512, 1024, 2048)))
print("| filter | now |", " | ".join(f"{t} x {r}" for t, r in kinds), "|")
best = [0.0, 0.0]
for cin, cout in itertools.pairwise(widths[:4]):
    a = torch.randn(nz + 2, ny, nx, cin, device="cuda")
    b = torch.randn(nz, ny, nx, cout, device="cuda")
    turn, far = taps[1].contiguous(), 0.0
    c, d = rows(a), rows(b)
    shape = (ctypes.c_int64 * 5)(cin, cout, nz, ny, nx)
    want = torch.zeros(512, 27, cin, cout, device="cuda")
    run = a.data_ptr(), b.data_ptr(), shape, turn.data_ptr(), want.data_ptr(), 512, stream  # fmt: skip # noqa: E501
    row = [timed(lambda: old.mrlang_cuda_weights3(*run))]
    want.zero_()
    old.mrlang_cuda_weights3(*run)
    for T, blocks in kinds:
        made = torch.zeros(blocks, 27, cin, cout, device="cuda")
        call = cin, cout, T, c.data_ptr(), d.data_ptr(), nz, ny, nx, turn.data_ptr(), made.data_ptr(), blocks  # fmt: skip # noqa: E501
        row.append(timed(lambda: lib.trial_gradient(*call)))
        made.zero_()
        lib.trial_gradient(*call)
        far = max(far, apart(made.sum(0), want.sum(0)))
    best[0], best[1] = best[0] + row[0], best[1] + min(row)
    print(f"| {cin} to {cout} |", " | ".join(f"{t:.3f}" for t in row), f"| {far:.0e}")
print(f"all: {best[0]:.2f}, {best[1]:.2f}")
