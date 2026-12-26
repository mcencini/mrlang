"""Whether a NUFFT's transform gains from leaving out the lines that hold only zeros.

    MRLANG_LINES=1 python bench/fine_grid.py

At an upsampling of 1.25 the image fills 0.8 of the oversampled grid along each
axis, so three passes that leave the empty lines out move 1.1 GiB in place of 1.4
at 320^3 (one coil).  The generated line kernels make such passes for the
zero-filled convolution: ``upto`` stops them after each of the five, the third
being the last forward and the first back.  Beside them the library's transform
of the whole grid, in place, as cuFINUFFT asks for it.  Milliseconds for one coil
and the peak memory beside image, maps and answer.

A40, ms (fine_grid.jsonl), where the third pass there is also the first back:

| | 192^3 to 240^3 | 256^3 to 320^3 | 320^3 to 400^3 | 256^3 to 512^3 |
| --- | --- | --- | --- | --- |
| three passes (d5b99081) | 1.47 | 2.90 | 5.80 | 5.93 |
| there and back, five passes | 2.42 | 4.69 | | |
| cuFFT, one way | 1.68 | 3.93 | 8.10 | 16.49 |

At ff8c06f, before lengths with factors 3 and 5 had short stages, the three passes took
3.3, 4.5 and 15.4 ms and lost.  cuFFT with callbacks, as cuFINUFFT runs it here, takes
about 3/4 of these times, so at 1.25 times the size little is won.
Passes in place that also take the image and the maps in their first and last do pay at
1.25 too: runtime/cuda/nufft_lines.cuh.
"""

import math
import os
import sys
import time

import torch
from mrlang import _runtime
from mrlang._linop import FFT, Coils, Diagonal, Pad, _Compose

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tests"))
from card_memory import peak  # noqa: E402


def timed(run, reps=20):
    run()
    best = math.inf
    for _ in range(reps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return 1e3 * best


def lines(n, big, way):
    """One coil there and back through the generated kernel, or None if it did not
    run."""
    lead, full = (1, n, n, n), (1, big, big, big)
    C = Coils(torch.randn(lead, dtype=torch.complex64, device="cuda"), lead[1:])
    Z, F = Pad(lead, full, corner=True), FFT(full, axes=(1, 2, 3), centred=False)
    D = Diagonal(torch.ones(full[1:], device="cuda"), full)
    N = _Compose([C.H, Z.H, F.H, D, F, Z, C])
    x = torch.randn(lead[1:], dtype=torch.complex64, device="cuda")
    ran, was = _runtime.LINE_CALLS["fused"], _runtime.tune_lines(**way)
    try:
        ms = timed(lambda: N(x))
        top = peak(lambda: N(x))[1]
    finally:
        _runtime.tune_lines(**was)
    return (ms, top) if _runtime.LINE_CALLS["fused"] > ran else (math.nan, top)


def library(big):
    grid = torch.randn((big,) * 3, dtype=torch.complex64, device="cuda")

    def transform():
        torch.fft.fftn(grid, out=grid)

    once = timed(lambda: grid.mul_(1.0))
    speed = 16e-6 * grid.numel() / once
    return (timed(transform), peak(transform)[1]), (once, 0.0), speed


def main():
    print("| image | grid | way | ms | MiB |\n| --- | --- | --- | --- | --- |")
    ways = [{"upto": k} for k in (1, 2, 3, 4)] + [{"slabs": 1, "upto": 3}]
    ways += [{"slabs": 1}, {"upto": 0}]
    for n, big in ((256, 320), (192, 240), (320, 400), (256, 512)):
        rows = [(f"lines {way}", lines(n, big, way)) for way in ways]
        whole, once, speed = library(big)
        rows.append(("cuFFT, whole grid", whole))
        rows.append((f"read and write once, {speed:.0f} GB/s", once))
        for way, (ms, held) in rows:
            print(f"| {n}^3 | {big}^3 | {way} | {ms:.2f} | {held:.0f} |", flush=True)
        torch.cuda.empty_cache()


main()
