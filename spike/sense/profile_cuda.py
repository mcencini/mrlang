"""Where the time goes on a CUDA card, for the 8 x 256 x 256 SENSE operators.

Separates the fixed cost of a compiled call from the cost per element, using
the one-dimensional kernel of the first spike as a yardstick.
"""

import pathlib
import sys
import time

import mrlang_sense as ms
import torch
from test_sense import fftc, ref_adjoint, ref_forward

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "mlir_cpu"))
import mrlang_spike as spike  # noqa: E402


def best(fn, repeats=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    times.sort()
    return times[0] * 1e3, times[len(times) // 2] * 1e3


def main():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(256, 256, dtype=torch.complex64, generator=g).cuda()
    y = torch.randn(8, 256, 256, dtype=torch.complex64, generator=g).cuda()
    maps = torch.randn(8, 256, 256, dtype=torch.complex64, generator=g).cuda()
    mask = (torch.rand(256, 256, generator=g) < 0.4).float().cuda()
    flat = y.reshape(-1)
    tiny = flat[:1024].contiguous()
    rows = {
        "mrlang forward (2 kernels, 1 FFT)": lambda: ms.forward(x, maps, mask),
        "mrlang adjoint (3 kernels, 1 FFT)": lambda: ms.adjoint(y, maps, mask),
        "mrlang normal (4 kernels, 2 FFTs)": lambda: ms.normal(x, maps, mask),
        "PyTorch forward": lambda: ref_forward(x, maps, mask),
        "PyTorch adjoint": lambda: ref_adjoint(y, maps, mask),
        "PyTorch normal": lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask),
        "PyTorch fft2 alone, plain": lambda: torch.fft.fft2(y),
        "PyTorch fft2 alone, centered": lambda: fftc(y),
        "PyTorch one multiply": lambda: y * maps,
        "PyTorch empty(8,256,256)": lambda: torch.empty_like(y),
        "1-D mrlang kernel, 524288 elements": lambda: spike.diag_chain(
            flat, flat, flat
        ),
        "1-D mrlang kernel, 1024 elements": lambda: spike.diag_chain(tiny, tiny, tiny),
    }
    for name, fn in rows.items():
        lo, mid = best(fn)
        print(f"{name:38s} best {lo:7.3f} ms   median {mid:7.3f} ms")


if __name__ == "__main__":
    main()
