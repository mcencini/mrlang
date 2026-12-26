"""The proximal step of the wavelet prior on a card, taken apart: every pass of
the transform along one axis, a level in one pass, and the whole step both ways.

    python bench/wavelet_step.py --n 256 --rank 4 [--card 8G]
"""

import argparse
import ctypes
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import Taken  # noqa: E402
from mrlang import _native, _stream  # noqa: E402
from mrlang._runtime import wavelet_library  # noqa: E402
from mrlang._wavelet import AnyWavelet  # noqa: E402


def passes(shape, axes, family, timed):
    lib = wavelet_library("cuda")
    W = AnyWavelet(shape, axes, family=family)
    x = torch.randn(shape, dtype=torch.complex64, device="cuda")
    c = torch.zeros(W.oshape, dtype=torch.complex64, device="cuda")
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    strides = (ctypes.c_int64 * c.dim())(*c.stride())
    print(f"{shape} {family}, {W.levels} levels; {c.numel() / 2**17:.0f} MiB")
    print("along one axis, in place: axis, entries, there and back, ms")
    for s in W.steps:
        each = []
        for mode, bank in zip(W.modes, (0, 2 * W.taps), strict=True):
            filters = ctypes.byref(W.filters, 4 * bank)
            step = ctypes.byref(s)
            each.append(
                timed(
                    lambda m=mode, f=filters, s=step: lib.mrlang_cuda_wavelet(
                        ctypes.c_void_p(c.data_ptr()),
                        *(c.dim(), strides, s, ctypes.c_int64(1), f, W.taps, m, stream),
                    )
                )
            )
        print(f"  {s.axis} {s.n:4d} {each[0]:7.2f} {each[1]:7.2f}")

    def sizes(v):
        return (ctypes.c_int64 * len(v))(*v)

    where = [ctypes.c_void_p(t.data_ptr()) for t in (x, c)]
    shift = sizes([0] + [3] * len(axes))
    modes = (ctypes.c_int32 * 2)(*W.modes)
    first = [sizes(shape), sizes(W.oshape), shift, W.steps]

    def levels(count, there, again):
        error = lib.mrlang_cuda_wavelet_levels(
            *(*where, len(shape), *first, ctypes.c_int64(count), W.filters),
            *(W.taps, modes, ctypes.c_float(0.1), there, again, None, stream),
        )
        assert error == 0, error

    print(f"W(x) {timed(lambda: W(x)):.2f} ms, W.inverse(c) ", end="")
    print(f"{timed(lambda: W.inverse(c)):.2f} ms")
    print("a level in one pass, there and back, ms")
    for count, name in ((len(axes), "the finest"), (len(W.steps), "all")):
        each = timed(lambda n=count: levels(n, 1, 0)), timed(lambda n=count: levels(n, 0, 1))  # fmt: skip # noqa: E501
        print(f"  {name:10s} {each[0]:7.2f} {each[1]:7.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[256])
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--family", default="dau2")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--card", help="leave only this much of the card free")
    a = p.parse_args()
    space = tuple(a.n * 3 if len(a.n) == 1 else a.n)
    shape, axes = (a.rank, *space), tuple(range(1, 1 + len(space)))
    torch.zeros(1, device="cuda")
    if a.card:
        left = torch.cuda.mem_get_info()[0] - _stream._bytes(a.card)
        ballast = Taken(left)  # noqa: F841

    def timed(f, times=7):
        f()
        best = float("inf")
        for _ in range(times):
            torch.cuda.synchronize()
            start = time.perf_counter()
            f()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return 1e3 * best

    passes(shape, axes, a.family, timed)
    torch.cuda.empty_cache()
    b = torch.randn(shape, dtype=torch.complex64, device="cuda")
    normal = mr.Identity(shape) if hasattr(mr, "Identity") else mr.Diagonal(
        torch.ones((), device="cuda"), shape)  # fmt: skip
    joint = 0 if a.joint else ()
    old, results = _native.ProxStep._wavelet, []

    def without(self, *args):
        old(self, *args)
        self.c.levels = None

    for name, how in (("passes along an axis", without), ("levels in one pass", old)):
        _native.ProxStep._wavelet = how

        def solve(iters):
            prior = mr.priors.Wavelet(axes, 1e-3, joint, family=a.family)
            return mr.fista(normal, b, prior, step=0.5, iters=iters)

        with torch.no_grad():
            step = (timed(lambda: solve(12), 3) - timed(lambda: solve(2), 3)) / 10
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            held = torch.cuda.memory_allocated()
            results.append(solve(5))
            peak = (torch.cuda.max_memory_allocated() - held) >> 20
        print(f"fista without an encoding, {name}: {step:.2f} ms, {peak} MiB")
    off = (results[1] - results[0]).norm() / results[0].norm()
    print(f"  apart by {float(off):.1e}")


main()
