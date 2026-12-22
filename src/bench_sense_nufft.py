# ruff: noqa: B023, E501, F821, UP038
"""Coil maps fused into cuFINUFFT against the same steps run separately
(CUDA).  Prints time per application and the peak of PyTorch's allocations
during one, which is where the stack of coil images shows."""

import time

import torch

import mrlang as mr


def timed(f, v, reps=20):
    f(v)
    torch.cuda.synchronize()
    s = time.perf_counter()
    for _ in range(reps):
        f(v)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - s) / reps * 1e3
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = f(v)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    del out
    return ms, peak


def main():
    dev = "cuda"
    for spatial, coils, count in (((256, 256), 8, 204800), ((96, 96, 96), 8, 400000)):
        torch.manual_seed(0)
        ndim = len(spatial)
        sizes = torch.tensor(list(reversed(spatial)), dtype=torch.float32)
        traj = ((torch.rand(count, ndim) - 0.5) * sizes).to(dev)
        maps = torch.randn(coils, *spatial, dtype=torch.complex64, device=dev)
        w = torch.rand(count, device=dev)
        x = torch.randn(spatial, dtype=torch.complex64, device=dev)
        A = mr.NUFFT(traj, (coils, *spatial), weights=w, toeplitz=False)
        M = mr.Multiply(maps, ishape=spatial)
        E = A @ M
        y = E(x)
        cases = {
            "forward": (E, lambda v: A(M(v)), x),
            "adjoint": (E.H, lambda v: M.H(A.H(v)), y),
        }
        for name, (fused, separate, v) in cases.items():
            a, b = timed(fused, v), timed(separate, v)
            diff = float((fused(v) - separate(v)).norm() / separate(v).norm())
            print(
                f"{'x'.join(map(str, spatial))}, {coils} coils, {count} samples, {name}: "
                f"fused {a[0]:.3f} ms, peak {a[1]:.1f} MiB; separate {b[0]:.3f} ms, peak {b[1]:.1f} MiB; difference {diff:.1e}"
            )
        A.release()


if __name__ == "__main__":
    main()
