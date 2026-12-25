# ruff: noqa: B023
"""The normal operator of Cartesian lines with a plane kept in the card's cache
(plane.cu), beside mrlang's own: ms, MiB beside the operands, and how far apart.

    nvcc -O3 -std=c++17 -gencode arch=compute_70,code=compute_70 -Xcompiler -fPIC \\
        -shared plane.cu -o plane_card.so
    python bench/plane_in_cache/trial.py plane_card.so [planes P coils]

`bare` leaves the transforms out: what the traffic and the waiting cost alone.
"""

import ctypes
import lzma
import pathlib
import sys
import tempfile
import time

import mrlang as mr
import torch

KINDS = [  # lines a block, what stays with it, threads, blocks a processor
    *((8, 0, 256, 2), (8, 1, 256, 2), (8, 2, 256, 1), (8, 0, 256, 4)),
    *((4, 0, 128, 4), (4, 1, 128, 4), (4, 2, 128, 4), (4, 2, 256, 2)),
    *((16, 0, 256, 1), (16, 0, 256, 2)),
]


def opened(name):
    path = pathlib.Path(name)
    if path.suffix == ".xz":
        folder = tempfile.mkdtemp()
        path = pathlib.Path(folder, "plane_card.so")
        path.write_bytes(lzma.decompress(pathlib.Path(name).read_bytes()))
    return ctypes.CDLL(str(path))


def at(t):
    return ctypes.c_void_p(t.data_ptr())


def timed(f, runs=8):
    """The best of some runs of three."""
    f()
    best = float("inf")
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - start) / 3)
    return 1e3 * best


def main():
    lib = opened(sys.argv[1])
    planes, P, coils = map(int, sys.argv[2:5]) if len(sys.argv) > 2 else (256, 256, 8)
    torch.manual_seed(0)
    size = planes, P, P
    x = torch.randn(size, dtype=torch.complex64, device="cuda")
    maps = torch.randn((coils, *size), dtype=torch.complex64, device="cuda")
    mask = torch.rand(P, P, device="cuda") < 0.3
    A = mr.Sense(maps, mask=mask)
    want = A.N(x)
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    ms = timed(lambda: A.N(x))
    more = (torch.cuda.max_memory_allocated() - held) / 2**20
    print(f"{planes} x {P}^2, {coils} coils; mrlang {ms:.2f} ms, {more:.0f} MiB")

    table = torch.empty(P, dtype=torch.complex64)
    lib.plane_table(at(table), P)
    table = table.cuda()
    # The kernel's transform begins at frequency zero and at the first place: the
    # centred one of mrlang differs by signs, which cancel, and by the pattern's order.
    weight = torch.fft.ifftshift(mask.float()).contiguous() / P**2
    work = torch.zeros(128 * (P * P + 16), dtype=torch.complex64, device="cuda")
    out = torch.empty_like(x)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    print("lines keep threads each | planes at once | ms | MiB | bare ms | off by")
    for T, keep, threads, each in KINDS:

        def run(groups=0, bare=0):
            return lib.plane_normal(
                *map(at, (out, x, maps, weight, work, table)),
                *(coils, planes, P, T, keep, threads, each, groups, bare, stream),
            )

        most = run()
        if most <= 0:
            print(T, keep, threads, each, "| does not run:", most)
            continue
        for groups in sorted({most, max(1, most // 2), max(1, 3 * most // 4)}):
            out.zero_()
            run(groups)
            off = float((out - want).norm() / want.norm())
            ms, bare = (timed(lambda b=b: run(groups, b)) for b in (0, 1))  # noqa: B023
            room = groups * P * P * 8 / 2**20
            print(
                f"{T:2} {keep} {threads} {each} | {groups:3} | {ms:6.2f} | {room:4.1f}"
                f" | {bare:6.2f} | {off:.1e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
