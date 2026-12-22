# ruff: noqa: B023, E501, F821, UP038
"""A temporal basis under a sampling pattern: the normal operator with mask
and basis collapsed into a matrix per sample, against forming the frames.

    python tests/bench_subspace.py [cpu|cuda]
"""

import sys
import time

import mrlang as mr
import torch

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(0)
nc, K, T, n = 8, 4, 200, 192
maps = torch.randn(nc, n, n, dtype=torch.complex64, device=dev)
basis = torch.linalg.qr(torch.randn(T, K, dtype=torch.complex64))[0].to(dev)
mask = (torch.rand(T, n, n, device=dev) < 0.05).float()
x = torch.randn(K, n, n, dtype=torch.complex64, device=dev)
C = mr.Multiply(maps[:, None], ishape=(K, n, n))
F = mr.FFT(C.oshape, axes=(2, 3), centered=True)
B = mr.Mix(basis, C.oshape, axis=1)
E = mr.Multiply(mask, ishape=B.oshape) @ B @ F @ C


def frames(v):  # the same arithmetic in PyTorch, through the frames
    k = torch.fft.fftshift(
        torch.fft.fft2(
            torch.fft.ifftshift(maps[:, None] * v, dim=(-2, -1)), norm="ortho"
        ),
        dim=(-2, -1),
    )
    y = mask * torch.einsum("tk,ckyx->ctyx", basis, k)
    k = torch.einsum("tk,ctyx->ckyx", basis.conj(), mask * y)
    im = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )
    return (maps[:, None].conj() * im).sum(0)


def t(f, reps=5):
    f(x)
    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    s = time.perf_counter()
    for _ in range(reps):
        f(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - s) / reps * 1e3
    extra = (
        f", +{(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB at peak"
        if dev == "cuda"
        else ""
    )
    return f"{ms:.2f} ms{extra}"


N = E.N
W = N.factors[1].weights
print(f"{nc} coils, {K} coefficients, {T} frames, {n} x {n} on {dev}")
print(
    f"mrlang, collapsed: {t(N)}; kernel W holds {W.numel() * W.element_size() / 2**20:.0f} MiB"
)
print(f"PyTorch through the frames: {t(frames)}")
a, b = N(x), frames(x)
print("relative difference", float((a - b).norm() / b.norm()))
