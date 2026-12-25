# ruff: noqa: B023
"""How fast a card transforms lines in shared memory, and what holds it up.

    python bench/transform_alone/alone.py alone.so nowaits.so bitwise.so > alone.jsonl

The libraries are alone.cu, without its synchronisations (-DNO_WAITS), and with the
frequencies' order found bit by bit (-DMRLANG_BIT_BY_BIT; its first lines
say what is measured).  A step-point is a value times log2 of its line's length;
rates are of the whole card, in units of 1e9 step-points a second.  Five operations
of floating point make one.  The launches over rows and columns read and write 5 MiB,
which stay in the card's cache; the other transforms stay in shared memory.
"""

import ctypes
import json
import math
import sys
import time
from itertools import product

import torch

WAYS = {"full": 0, "registers": 1, "exchange": 2, "waits": 3}
FEW, MANY = 4, 12
TIMES = 200
torch.zeros(1, device="cuda")
stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
processors = torch.cuda.get_device_properties(0).multi_processor_count
wrong = torch.zeros(1, device="cuda")


def at(t):
    return ctypes.c_void_p(t.data_ptr())


def table(lib, P):
    t = torch.empty(P, dtype=torch.complex64)
    lib.alone_table(at(t), P)
    return t.cuda()


def least(f, runs=9):
    """Seconds, the best of some, or None where the library says it cannot."""
    best = math.inf
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if f() != 0:
            return None
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def rate(run, P, T, each):
    """1e9 step-points a second, and the values that came back wrong."""
    blocks = processors * each * 8
    wrong.zero_()
    times = [least(lambda n=n: run(blocks, n)) for n in (FEW, MANY)]
    if None in times:
        return None, run(blocks, FEW)
    points = blocks * (MANY - FEW) * 2 * T * P * math.log2(P)
    return points / (times[1] - times[0]) / 1e9, int(wrong.item())


def say(**what):
    print(json.dumps(what), flush=True)


def in_shared_memory(lib, bare):
    for P in (256, 512, 128, 384, 192):
        t = table(lib, P)
        for T, threads, each in (
            *((8, 256, 1), (8, 256, 2), (8, 256, 4), (8, 128, 2), (8, 128, 4)),
            *((4, 128, 4), (4, 128, 8), (4, 64, 8), (4, 256, 2), (4, 256, 4)),
            *((16, 256, 1), (16, 256, 2), (16, 512, 2), (2, 64, 8)),
        ):
            for name, way in WAYS.items():
                for library, waits in ((lib, 1), (bare, 0)):
                    if name in ("registers", "waits") and not waits:
                        continue

                    def run(blocks, n, library=library, way=way):
                        shape = way, P, T, threads, each, blocks, n
                        return library.alone_rounds(*shape, at(t), at(wrong), stream)

                    got, off = rate(run, P, T, each)
                    if got is None:
                        say(way=name, P=P, T=T, threads=threads, each=each, refused=off)
                        continue
                    say(
                        **dict(way=name, waits=waits, P=P, T=T, threads=threads),
                        **dict(each=each, rate=round(got), wrong=off),
                    )
        for T in (1, 4, 8):
            for each in (1, 2, 4, 8):

                def run(blocks, n):
                    return lib.alone_dx(P, T, each, blocks, n, at(wrong), stream)

                got, off = rate(run, P, T, each)
                if got is not None:
                    say(way="cuFFTDx", P=P, T=T, each=each, rate=round(got), wrong=off)


def cufft():
    """The library PyTorch has loaded."""
    with open("/proc/self/maps") as maps:
        paths = {line.split()[-1] for line in maps if "libcufft.so" in line}
    return ctypes.CDLL(paths.pop())


def launched(name, run, y, want, points, **shape):
    """us of one of many launches over the rows, and how far from cuFFT's."""
    y.zero_()
    seconds = least(run)
    if seconds is None:
        say(way=name, refused=run(), **shape)
        return
    us = 1e6 * seconds / TIMES
    off = float((y - want).norm() / want.norm())
    say(way=name, **shape, us=us, rate=points / us, off=off)


def through_the_cache(lib):
    """A launch over rows in the cache: cuFFT, ours, ours without its transform."""
    fft, times = cufft(), TIMES
    empty = least(lambda: lib.alone_empty(times, stream))
    say(way="empty launch", us=1e6 * empty / times)
    for P in (256, 512, 384, 192):
        rows = (5 << 20) // (16 * P) // 32 * 32  # source and target: 5 MiB
        x = torch.randn(rows, P, dtype=torch.complex64, device="cuda")
        y, t, plan = torch.empty_like(x), table(lib, P), ctypes.c_int()
        assert fft.cufftPlan1d(ctypes.byref(plan), P, 0x29, rows) == 0
        assert fft.cufftSetStream(plan, stream) == 0

        def theirs():
            return max(fft.cufftExecC2C(plan, at(x), at(y), -1) for _ in range(times))

        want = torch.fft.fft(x)
        points = rows * P * math.log2(P) / 1e3
        us = 1e6 * least(theirs) / times
        off = float((y - want).norm() / want.norm())
        say(way="cuFFT launch", P=P, rows=rows, us=us, rate=points / us, off=off)
        wide = 16 if P == 256 else 8  # values a thread holds
        for columns in (0, 1):
            of = "columns" if columns else "rows"
            a = x.T.contiguous() if columns else x
            out, hope = torch.empty_like(a), want.T if columns else want
            kinds = {"tile": (0, 0), "tile, no transform": (1, 0)}
            kinds |= {"straight": (0, 1), "straight, table in the cache": (0, 2)}
            # as the line kernels have them, and with as many threads as there are runs
            shapes = {(4, 128), (4, 256), (8, 256), (2, 128)}
            shapes |= {(T, P // wide * T) for T in (2, 4, 8, 16) if P * T <= 4096}
            for (name, (bare, how)), (T, n) in product(kinds.items(), sorted(shapes)):

                def ours():
                    shape = P, T, n, rows, bare, how, columns, times
                    return lib.alone_row(*shape, at(t), at(a), at(out), stream)

                launched(f"{of}, {name}", ours, out, hope, points, P=P, T=T, threads=n)
            for T, regs in product((1, 2, 4, 8, 16), (48, 80)):

                def known():
                    shape = P, T, regs, rows, columns, times
                    return lib.alone_known(*shape, at(t), at(a), at(out), stream)

                name = f"{of}, straight, known length"
                launched(name, known, out, hope, points, P=P, T=T, registers=regs)
            # Only the first library has cuFFTDx.
            for T in (1, 4, 8) if hasattr(lib, "alone_dx_row") else ():

                def dx():
                    shape = P, T, rows, columns, times
                    return lib.alone_dx_row(*shape, at(a), at(out), stream)

                launched(f"{of}, cuFFTDx", dx, out, hope, points, P=P, T=T)
        fft.cufftDestroy(plan)


def meetings(lib):
    """The blocks of a slice wait for each other, in all slices at once: us a time."""
    counters = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
    hows = {"as in plane.cuh": (0, 0), "no counter": (2, 0)}
    hows |= {f"looks {pause} clocks apart": (1, pause) for pause in (100, 400, 1000)}
    for K, slices, threads, each in (
        *((32, 5, 256, 2), (32, 1, 256, 2), (32, 2, 256, 1), (24, 7, 256, 2)),
        *((84, 1, 256, 1), (168, 1, 256, 2), (84, 2, 256, 2), (16, 5, 256, 1)),
    ):
        for apart in (32, 1024):
            for name, (how, pause) in hows.items():

                def run(n):
                    counters.zero_()
                    shape = K, slices, threads, each, n, how, pause, apart
                    return lib.alone_meet(*shape, at(counters), stream)

                few, many = (least(lambda n=n: run(n)) for n in (200, 1200))
                if None in (few, many):
                    say(
                        way="meeting",
                        blocks=K,
                        slices=slices,
                        each=each,
                        refused=run(1),
                    )
                    break
                say(
                    **dict(way="meeting", how=name, blocks=K, slices=slices),
                    **dict(each=each, apart=apart, us=1e6 * (many - few) / 1000),
                )


def main():
    libraries = [ctypes.CDLL(name) for name in sys.argv[1:3]]
    slow = [ctypes.CDLL(name) for name in sys.argv[3:]]  # MRLANG_BIT_BY_BIT
    torch.fft.fft(torch.zeros(64, dtype=torch.complex64, device="cuda"))
    through_the_cache(libraries[0])
    for lib in slow:
        say(way="the same, frequencies found bit by bit")
        through_the_cache(lib)
    meetings(libraries[0])
    in_shared_memory(*libraries)


if __name__ == "__main__":
    main()
