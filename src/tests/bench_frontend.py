# ruff: noqa: B023, E501, F821, UP038
"""Speed and first-call cost of frontend-built SENSE against PyTorch."""

import sys
import time

import mrlang as mr
import torch
from test_frontend import problem, ref_adjoint, ref_forward, sense


def best(fn, repeats, sync):
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    shapes = [
        (8, 256, 256),
        (8, 250, 250),
        (8, 255, 255),
        (32, 320, 320),
        (32, 321, 321),
        (2, 16, 16),
    ]
    print(f"device {device}, torch threads {torch.get_num_threads()}")
    for shape in shapes:
        x, _, maps, mask = problem(shape, device)
        A = sense(maps, mask)
        t = time.perf_counter()
        A.N(x)
        sync()
        first = (time.perf_counter() - t) * 1e3
        n = 200 if device == "cuda" else 15
        ours = best(lambda: A.N(x), n, sync)
        theirs = best(
            lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask), n, sync
        )
        print(
            f"{shape!s:>14}  normal: mrlang {ours:8.3f} ms  PyTorch {theirs:8.3f} ms  first call {first:7.2f} ms"
        )
    print(A.N.plan(device))

    # Non-Cartesian normal operator without gridding (Toeplitz), 8 coils.
    nc, shape, big = 8, (256, 256), (512, 512)
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(nc, *shape, dtype=torch.complex64, generator=g).to(device)
    T = torch.randn(big, dtype=torch.complex64, generator=g).to(device)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    C = mr.Multiply(maps, ishape=shape)
    P = mr.Pad(maps.shape, (nc, *big))
    F = mr.FFT((nc, *big), axes=(1, 2), centered=True)
    N = C.H @ P.H @ F.H @ mr.Multiply(T, ishape=(nc, *big)) @ F @ P @ C

    def fftc(v, inverse=False):
        f = torch.fft.ifftn if inverse else torch.fft.fftn
        return torch.fft.fftshift(
            f(torch.fft.ifftshift(v, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
            dim=(-2, -1),
        )

    def reference(v):
        p = torch.zeros(nc, *big, dtype=v.dtype, device=v.device)
        p[:, 128:384, 128:384] = maps * v
        return (maps.conj() * fftc(T * fftc(p), True)[:, 128:384, 128:384]).sum(0)

    n = 200 if device == "cuda" else 15
    err = ((N(x) - reference(x)).norm() / reference(x).norm()).item()
    print(
        f"Toeplitz normal, 8 x 256 x 256 on a 512 x 512 grid: mrlang {best(lambda: N(x), n, sync):8.3f} ms  "
        f"PyTorch {best(lambda: reference(x), n, sync):8.3f} ms  (relative difference {err:.1e})"
    )


if __name__ == "__main__":
    main()
