# ruff: noqa: B023, E501, F821, UP038
"""NUFFT timings and, on CUDA, peak card memory.

    python tests/bench_nufft.py [cpu|cuda]

Card memory is read from the driver (free memory before and at the lowest
point seen), because cuFINUFFT allocates outside PyTorch's allocator.
"""

import sys
import time

import mrlang as mr
import torch

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
cuda = device == "cuda"
torch.manual_seed(0)
nc, n = 8, 256
m = 400 * 512
traj = ((torch.rand(m, 2) - 0.5) * n).to(device)
maps = torch.randn(nc, n, n, dtype=torch.complex64, device=device)
x = torch.randn(n, n, dtype=torch.complex64, device=device)


def sync():
    if cuda:
        torch.cuda.synchronize()


def used():
    free, total = torch.cuda.mem_get_info()
    return total - free


def measure(f, reps=5):
    """Milliseconds per call and, on CUDA, MiB the card gained at its peak."""
    f()
    sync()
    base = used() if cuda else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        start_alloc = torch.cuda.memory_allocated()
    s = time.perf_counter()
    peak = base
    for _ in range(reps):
        f()
        if cuda:
            peak = max(peak, used())
    sync()
    ms = (time.perf_counter() - s) / reps * 1e3
    if not cuda:
        return f"{ms:.1f} ms"
    torch_peak = (torch.cuda.max_memory_allocated() - start_alloc) / 2**20
    return f"{ms:.2f} ms (+{torch_peak:.0f} MiB of tensors at peak)"


if cuda:
    torch.cuda.init()
    sync()
    torch.cuda.empty_cache()
    before = used()
A = mr.NUFFT(traj, (nc, n, n))
C = mr.Multiply(maps, ishape=(n, n))
E = A @ C
y = E(x)
sync()
if cuda:
    print(
        f"card memory held after the first forward (plan, fine grid, kernels, tensors): {(used() - before) / 2**20:.0f} MiB"
    )
s = time.perf_counter()
N = E.H @ E
N(x)
sync()
setup = (time.perf_counter() - s) * 1e3
E2 = mr.NUFFT(traj, (nc, n, n), toeplitz=False) @ C
N2 = E2.H @ E2
where = (
    mr.cpu_level() + f", {torch.get_num_threads()} threads"
    if not cuda
    else torch.cuda.get_device_name()
)
print(
    f"{where}, {nc} coils {n}x{n}, {m} samples, tolerance {mr.NUFFT.__init__.__defaults__[2]}, upsampling {mr.NUFFT.__init__.__defaults__[3]}"
)
print("forward           ", measure(lambda: E(x)))
print("adjoint           ", measure(lambda: E.H(y)))
print("normal by gridding", measure(lambda: N2(x)))
print("normal Toeplitz   ", measure(lambda: N(x)), f"(setup once {setup:.0f} ms)")
a, b = N(x), N2(x)
print(
    "Toeplitz against gridding, relative difference", float((a - b).norm() / b.norm())
)
if cuda:
    A.release()
    E2.factors[0].release()
    del y, a, b
    sync()
    torch.cuda.empty_cache()
    print(
        f"card memory still held after release, Toeplitz operator kept: {(used() - before) / 2**20:.0f} MiB"
    )
    # PyTorch reference for the Toeplitz normal: same arithmetic with torch.fft.
# Accuracy of the defaults at this size, against a tight transform.
T = mr.NUFFT(traj, (nc, n, n), tolerance=1e-6, upsampling=2.0)
cx = maps * x
fa, fb = A(cx), T(cx)
ya = fb.clone()
ha, hb = A.H(ya), T.H(ya)
print(
    f"accuracy of the defaults: forward {float((fa - fb).norm() / fb.norm()):.1e}, adjoint {float((ha - hb).norm() / hb.norm()):.1e}"
)
del T
n3 = 64
traj3 = ((torch.rand(100000, 3) - 0.5) * n3).to(device)
x3 = torch.randn(2, n3, n3, n3, dtype=torch.complex64, device=device)
A3 = mr.NUFFT(traj3, (2, n3, n3, n3))
T3 = mr.NUFFT(traj3, (2, n3, n3, n3), tolerance=1e-6, upsampling=2.0)
fa, fb = A3(x3), T3(x3)
print(
    f"3-D, 2 x {n3}^3, 100000 samples: forward {measure(lambda: A3(x3))}, adjoint {measure(lambda: A3.H(fb))}, accuracy {float((fa - fb).norm() / fb.norm()):.1e}"
)
del A3, T3
if cuda:
    L = mr.NUFFT(traj, (nc, n, n), low_memory=True)
    print(
        "alternating forward and adjoint, two plans",
        measure(lambda: A.H(A(cx))),
        "| one plan (low_memory)",
        measure(lambda: L.H(L(cx))),
    )
    del L
try:
    import bartorch  # noqa: F401
    from bartorch import linop as bl

    bt = traj.cpu().reshape(1, m, 2)
    B = bl.NUFFT(torch.cat([bt, torch.zeros(1, m, 1)], -1).to(device), (nc, n, n))
    xb = maps * x
    yb = B(xb)
    sync()
    print("bartorch forward  ", measure(lambda: B(xb)))
    print("bartorch adjoint  ", measure(lambda: B.H(yb)))
    for name in ("N", "normal"):
        if hasattr(B, name):
            BN = getattr(B, name)
            print("bartorch normal   ", measure(lambda: BN(xb)))
            break
    else:
        print(
            "bartorch normal not compared: no N or normal on its operator; attributes:",
            [a for a in dir(B) if not a.startswith("_")][:20],
        )
except Exception as err:  # bartorch is optional here
    print(f"bartorch not compared: {type(err).__name__}: {str(err)[:120]}")
