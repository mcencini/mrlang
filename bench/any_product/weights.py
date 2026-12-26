"""Normal operators whose kinds of weights the hand-kept list of kernels lacked.

    MRLANG_LINES_LIBRARY=... python bench/any_product/weights.py [cuda|cpu] [n] [times]

A line for each product: whether one kernel does it, the smallest and the median time in
ms, PyTorch's peak over what the operands take in MiB, and the error against the same
product cut into its transforms.
"""

import gc
import statistics
import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime

HALF = torch.bfloat16


def cases(n, device):
    """name: the operator, from kinds of weights that people's data come in."""
    g = torch.Generator().manual_seed(1)

    def cplx(*s):
        return torch.randn(*s, dtype=torch.complex64, generator=g).to(device)

    def mask(*s):
        return (torch.rand(*s, generator=g) < 0.4).float().to(device)

    def normal(C, M, axes):
        F = mr.FFT(C.oshape, axes=axes)
        return C.H @ F.H @ M @ F @ C

    vol, flat = (n, n, n), (n, n)
    C = mr.Coils(cplx(8, *vol), vol)
    kernel = mr.Diagonal(cplx(*vol), C.oshape)
    yield "volume, complex weight", normal(C, kernel, (1, 2, 3))
    C = mr.Coils(cplx(8, 4, *vol), (4, *vol), storage=HALF)
    one = mr.Diagonal(mask(*vol), C.oshape)
    yield "4 volumes, maps each, one pattern", normal(C, one, (2, 3, 4))
    each = mr.Diagonal(mask(4, *vol), C.oshape)
    yield "4 volumes, maps each, a pattern each", normal(C, each, (2, 3, 4))
    C = mr.Coils(cplx(8, 32, *flat), (32, *flat), storage=HALF)
    yield "32 planes, maps each, complex weight", normal(
        C, mr.Diagonal(cplx(32, *flat), C.oshape), (2, 3)
    )


def error(op, x, y):
    """Against the same sums written out with torch, a coil after another."""
    factors = op._factors()
    middle = next(f.weights for f in factors if type(f) is mr.Diagonal)
    maps = factors[-1].weights
    if not maps.is_complex():
        maps = torch.view_as_complex(maps.float())
    axes = factors[-2].axes
    dim = [a - len(factors[-2].ishape) for a in axes]
    out = torch.zeros_like(y)
    for c in maps:
        z = torch.fft.fftshift(
            torch.fft.fftn(torch.fft.ifftshift(c * x, dim), dim=dim, norm="ortho"), dim
        )
        z = torch.fft.fftshift(
            torch.fft.ifftn(
                torch.fft.ifftshift(z * middle, dim), dim=dim, norm="ortho"
            ),
            dim,
        )
        out += c.conj() * z
    return float((out - y).norm() / out.norm())


def main():
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    card = device.type == "cuda"
    if card:
        device = torch.device("cuda", 0)
    for name, op in cases(n, device):
        x = torch.randn(op.ishape, dtype=torch.complex64, device=device)
        whole = _runtime.line_kernel(op, device)
        y = op(x)
        off = error(op, x, y)
        times = []
        op(x)
        gc.collect()
        if card:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        for _ in range(repeats):
            if card:
                torch.cuda.synchronize()
            t = time.perf_counter()
            op(x)
            if card:
                torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - t))
        peak = (torch.cuda.max_memory_allocated() - before) / 2**20 if card else 0
        said = f"{min(times):8.2f} {statistics.median(times):8.2f} ms {peak:7.0f} MiB"
        print(f"{name:40s} {whole!s:5} {said}  {off:.1e}", flush=True)
        del op, x, y
        gc.collect()


if __name__ == "__main__":
    main()
