# ruff: noqa: B023, E402, E501, F821, UP038
"""Slabs and the dual stream on an NVIDIA card: SENSE normal operator with the
coil maps on the card (whole, and in slabs) and in page-locked host memory
under a small budget.  Prints time per application and the peak of device
memory above what was resident before the call (PyTorch's allocations plus
mrlang's own temporaries, from the driver's free-memory counter)."""

import sys
import time

import mrlang as mr
import torch

dev = "cuda"
nc, n = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (32, 320)
full = len(sys.argv) > 3  # also the case that needs the bank on the card
torch.manual_seed(0)
maps_host = mr.pin(torch.randn(nc, n, n, dtype=torch.complex64))
mask = (torch.rand(n, n, device=dev) < 0.3).float()
x = torch.randn(n, n, dtype=torch.complex64, device=dev)
F = mr.FFT((nc, n, n), axes=(-2, -1), centred=True)
P = mr.Sampling(mask, (nc, n, n))
bank = maps_host.numel() * 8 / 2**20
print(
    f"{nc} coils, {n} x {n}: the bank of coil maps is {bank:.0f} MiB; free on the card {torch.cuda.mem_get_info()[0] / 2**20:.0f} MiB"
)


def measure(op, v, reps=10):
    op(v)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        op(v)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / reps * 1e3
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_t = torch.cuda.memory_allocated()
    out = op(v)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base_t) / 2**20
    return ms, peak, out


maps_dev = maps_host.to(dev)
Cd = mr.Coils(maps_dev, (n, n))
measure((P @ F @ Cd).N, x)  # warm the card before the first figure
with mr.memory(slab=nc):
    ms, peak, ref = measure((P @ F @ Cd).N, x)
print(
    f"maps on the card, whole:            {ms:7.2f} ms, PyTorch peak {peak:6.1f} MiB (plus one coil-sized temporary of {bank:.0f} MiB inside the kernel)"
)
op = (P @ F @ Cd).N
ms, peak, out = measure(op, x)
print(
    f"maps on the card, as planned:       {ms:7.2f} ms, PyTorch peak {peak:6.1f} MiB, difference {float((out - ref).abs().max() / ref.abs().max()):.1e}"
)
print("    " + op.plan(dev).splitlines()[-1].strip())
for slab in (nc // 2, nc // 4, max(nc // 8, 1), 1):
    with mr.memory(slab=slab):
        ms, peak, out = measure((P @ F @ Cd).N, x)
    print(
        f"maps on the card, slabs of {slab:3d}:     {ms:7.2f} ms, PyTorch peak {peak:6.1f} MiB (kernel temporary {bank * slab / nc:.0f} MiB), difference {float((out - ref).norm() / ref.norm()):.1e}"
    )
del Cd, maps_dev
torch.cuda.empty_cache()
resident = torch.cuda.memory_allocated() / 2**20
Ch = mr.Coils(maps_host, (n, n))
for budget in (bank / 4, bank / 16):
    for streams in (2, 1):
        with mr.memory(budget=int(budget * 2**20), streams=streams):
            N = (P @ F @ Ch).N
            ms, peak, out = measure(N, x)
            line = N.plan(dev).splitlines()[-2].strip()
        print(
            f"maps on the host, budget {budget:5.0f} MiB, {streams} stream(s): {ms:7.2f} ms, PyTorch peak {peak:6.1f} MiB, difference {float((out - ref).norm() / ref.norm()):.1e}"
        )
        print("   ", line)
        del N
        torch.cuda.empty_cache()
with mr.memory(budget=int(bank / 4 * 2**20)):
    N = (P @ F @ Ch).N
    t = time.perf_counter()
    sol = mr.cg(N, N(x), iters=10)
    torch.cuda.synchronize()
    print(
        f"10 CG iterations with the maps on the host: {(time.perf_counter() - t) * 1e3:.0f} ms"
    )
