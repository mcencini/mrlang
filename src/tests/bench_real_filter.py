"""Time and memory of filters of real images in k-space: a susceptibility map's field
(one filter) and the normal operator with weights (two).

    python src/tests/bench_real_filter.py cpu|cuda [z,y,x ...]

``pairs`` is what solvers run for a real image (runtime/real_filter.h), ``complex``
the same operator on complex images, and ``rfftn`` PyTorch's real transforms, which are
cuFFT's on a card.  Memory is what a run takes at its peak beyond the image, the
function and the weights, the result included.
"""

import ctypes
import sys
import time

import mrlang as mr
import torch
from mrlang import _real

kind = sys.argv[1] if len(sys.argv) > 1 else "cpu"
SIZES = sys.argv[2:] or ["256,256,256", "192,256,160", "384,384,128", "320,320,240"]
cuda, device = kind == "cuda", torch.device(kind)


def resident() -> int:
    with open("/proc/self/status") as f:
        return next(int(v.split()[1]) for v in f if v.startswith("VmHWM")) * 1024


def measured(run, times=7):
    """Milliseconds, the middle of some runs, and MiB at the peak."""
    run()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    else:
        ctypes.CDLL(None).malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        before = resident()
    took = []
    for _ in range(times):
        start = time.perf_counter()
        run()
        if cuda:
            torch.cuda.synchronize()
        took.append(time.perf_counter() - start)
    most = torch.cuda.max_memory_allocated() if cuda else resident()
    return sorted(took)[times // 2] * 1e3, (most - before) / 2**20


for size in SIZES:
    n = tuple(map(int, size.split(",")))
    k = [torch.fft.fftshift(torch.fft.fftfreq(m)) for m in n]
    k = torch.meshgrid(*k, indexing="ij")
    square = sum(a * a for a in k)
    d = torch.where(square > 0, 1 / 3 - k[0] ** 2 / square.clamp(min=1e-12), 0.0)
    d = d.to(device)
    del k, square
    w = torch.rand(n, device=device)
    F, R = mr.FFT(n, (0, 1, 2)), mr.RealImage(None, n)
    one = mr.Diagonal(d) @ F
    two = mr.Diagonal(w) @ F.H @ one
    half = torch.fft.ifftshift(d)[..., : n[-1] // 2 + 1].clone()
    x = torch.randn(n, device=device)
    pairs = torch.view_as_complex(x.view(*n[:-1], -1, 2))

    def plain(v, by, n=n):
        return torch.fft.irfftn(torch.fft.rfftn(v).mul_(by).mul_(by), s=n)

    def weighted(v, by, w=w, n=n):
        field = torch.fft.irfftn(torch.fft.rfftn(v).mul_(by), s=n).mul_(w).mul_(w)
        return torch.fft.irfftn(torch.fft.rfftn(field).mul_(by), s=n)

    print(f"{size} on {kind}, ms / MiB")
    for name, A, reference in ("filter", one, plain), ("weights", two, weighted):
        N, C = _real.halved((A @ R).N, device), A.N
        z = x + 0j
        y = torch.view_as_real(N(pairs)).reshape(n)
        off = max(
            float((y - v).norm() / y.norm()) for v in (C(z).real, reference(x, half))
        )
        rows = [measured(lambda N=N, p=pairs: N(p)), measured(lambda C=C, z=z: C(z))]
        rows.append(measured(lambda f=reference, x=x, h=half: f(x, h)))
        rows = [f"{ms:8.2f} / {mib:5.0f}" for ms, mib in rows]
        line = "   ".join(map(str.__add__, ("pairs", "complex", "rfftn"), rows))
        print(f"  {name:8} {line}   differ by {off:.0e}")
