"""y and x of a 3-D Toeplitz normal in the card's cache, one coil: ms, planes at once,
and how far from torch.fft.

    python bench/volume_in_cache/volume.py volume.so

Compare with the passes along those axes today, by_pass.py of the same size (its z
passes stay as they are).
"""

import ctypes
import math
import sys
import time
from functools import partial
from itertools import product

import torch

lib = ctypes.CDLL(sys.argv[1])
new = dict(device="cuda")
stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def at(t):
    return ctypes.c_void_p(t.data_ptr())


def table(P):
    k = torch.arange(P, dtype=torch.float64, **new)
    return torch.exp(-2j * math.pi * k / P).to(torch.complex64)


def plane_of(f, z, N):
    """The function of one plane, both halves of its rows in their natural order."""
    full = torch.empty(len(f), 2 * N, 2 * N, **new)
    full[:, 0::2], full[:, 1::2] = f[:, z, 0].float(), f[:, z, 1].float()
    return full


def by_torch(V, f, z, N, R):
    k = torch.fft.fft2(V[:, z], s=(2 * N, 2 * N))
    out, full = torch.zeros_like(k), plane_of(f, z, N)
    for a in range(R):
        for b in range(R):
            i, j = max(a, b), min(a, b)
            out[a] += full[i * (i + 1) // 2 + j] * k[b]
    return torch.fft.ifft2(out, norm="forward")[..., :N, :N]


def timed(run, V, V0):
    best = float("inf")
    for _ in range(12):
        V.copy_(V0)
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return 1e3 * best


def compared(N, R):
    torch.manual_seed(0)
    t0, t1 = table(N), table(2 * N)
    real = torch.bfloat16 if R > 1 else torch.float32
    f = torch.rand(R * (R + 1) // 2, 2 * N, 2, N, 2 * N, **new)
    f = (f / (4 * N * N)).to(real)
    V0 = torch.randn(R, 2 * N, N, N, dtype=torch.complex64, **new)
    V = V0.clone()
    work = torch.empty(16, R, N, N, dtype=torch.complex64, **new)
    met = torch.zeros(4096, dtype=torch.int32, **new)
    seen = (0, 1, N, 2 * N - 1)
    want = torch.stack([by_torch(V0, f, z, N, R) for z in seen], 1)

    def planes(known, straight, T, groups, bare):
        how = N, R, int(R > 1), known, straight, T, groups, bare
        own = at(work), at(met), at(t0), at(t1)
        return lib.volume_planes(at(V), at(f), *own, *how, stream)

    kinds = (0, 0), (0, 1), (1, 1)
    for kind, T, groups in product(kinds, (16, 8, 6, 4), (0, 1, 2, 4)):
        V.copy_(V0)
        got = planes(*kind, T, groups, 0)
        torch.cuda.synchronize()
        if got <= 0:
            if groups == 0:
                print(f"{N} rank {R} T {T}: refused {got}", flush=True)
            continue
        off = float((V[:, seen] - want).norm() / want.norm())
        full, bare = (
            timed(partial(planes, *kind, T, groups, i), V, V0) for i in (0, 1)
        )
        print(
            f"{N} rank {R} known {kind[0]} straight {kind[1]} T {T:2} planes {got:2}"
            f" {full:7.3f} ms, without transforms {bare:7.3f}, off {off:.1e}",
            flush=True,
        )


def main():
    for N, R in ((192, 4), (256, 4), (192, 1), (256, 1)):
        compared(N, R)


if __name__ == "__main__":
    main()
