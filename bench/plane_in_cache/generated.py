"""The compiler's kernels that keep a plane in the card's cache (plane.cuh) beside
the other ways to run the same normal operator: ms, MiB beside the operands, and how
far from plain torch.fft.

    python bench/plane_in_cache/generated.py KIND ITEMS P COILS

KIND: slices (Cartesian lines, maps for every slice), filled (slices of a Toeplitz
normal, transforms of twice the size), subspace (the same with a real matrix across
RANK coefficients, 4 unless given behind COILS), volume (that of an image of ITEMS x
P x P with RANK coefficients: no planes, but the same transforms) cine (frames of one
slice, each with lines of its own), basis (ITEMS contrasts of a slice in RANK
coefficients of a temporal basis, whole lines), stacked (the same with maps for each, as
slices have) or lines (a volume whose readout of ITEMS places lies
last in memory).
One case and one way per process, chosen from outside:

    MRLANG_WISDOM=0                                    as mrlang chooses
    MRLANG_WISDOM=0 MRLANG_LINES=1 MRLANG_PLANES=0     line kernels, pass after pass
    MRLANG_WISDOM=0 MRLANG_LINES=1                     a plane in the cache
    MRLANG_PLANES_KEPT=0                               its maps read twice a coil
                                                       (N: but for N rows in 8)
    MRLANG_AGAIN=5000                                  so many products, all the same?
"""

import os
import sys
import time

import mrlang as mr
import torch
from mrlang._layout import _Placed
from mrlang._linop import Pad


def subspace(items, P, coils, rank):
    new = dict(dtype=torch.complex64, device="cuda")
    image, N = (items, rank, P, P), 2 * P
    wide = (coils, items, rank, N, N)
    maps = torch.randn(coils, items, 1, P, P, **new)
    table = torch.rand(rank * (rank + 1) // 2, N, N, device="cuda")
    C = _Placed(maps, image, False)
    F = mr.FFT(wide, axes=(3, 4), centred=False)
    Z = Pad((coils, *image), wide, corner=True)
    K = mr.Mix(table, wide, axis=2, packed=True)

    def plain(x):
        y = torch.zeros_like(x)
        for m in maps:
            k = torch.fft.fft2(m * x, s=(N, N), norm="ortho")
            out, at = torch.zeros_like(k), 0
            for hi in range(rank):
                for lo in range(hi + 1):
                    out[:, lo] += table[at] * k[:, hi]
                    if lo != hi:
                        out[:, hi] += table[at] * k[:, lo]
                    at += 1
            y += m.conj() * torch.fft.ifft2(out, norm="ortho")[..., :P, :P]
        return y

    return C.H @ Z.H @ F.H @ K @ F @ Z @ C, torch.randn(image, **new), plain


def volume(items, P, coils, rank):
    new = dict(dtype=torch.complex64, device="cuda")
    image = (rank, items, P, P)
    wide = (coils, rank, *(2 * n for n in image[1:]))
    maps = torch.randn(coils, 1, *image[1:], **new)
    table = torch.rand(rank * (rank + 1) // 2, *wide[2:], device="cuda")
    C = mr.Coils(maps, image)
    F = mr.FFT(wide, axes=(2, 3, 4), centred=False)
    Z = Pad((coils, *image), wide, corner=True)
    K = mr.Mix(table, wide, axis=1, packed=True)

    def plain(x):
        y = torch.zeros_like(x)
        for m in maps:
            k = torch.fft.fftn(m * x, s=wide[2:], norm="ortho")
            for lo in range(rank):
                out = torch.zeros_like(k[0])
                for hi in range(rank):
                    a, b = max(lo, hi), min(lo, hi)
                    out += table[a * (a + 1) // 2 + b] * k[hi]
                out = torch.fft.ifftn(out, norm="ortho")[:items, :P, :P]
                y[lo] += m[0].conj() * out
        return y

    return C.H @ Z.H @ F.H @ K @ F @ Z @ C, torch.randn(image, **new), plain


def cine(items, P, coils, _):
    """bench/cases.py, normal-cine: frames of a slice, each with lines of its own."""
    new = dict(dtype=torch.complex64, device="cuda")
    maps = torch.randn(coils, P, P, **new)
    mask = (torch.rand(items, P, 1, device="cuda") < 0.3).float()

    def plain(x):
        order = torch.fft.ifftshift(mask, -2)
        y = torch.zeros_like(x)
        for m in maps:
            y += m.conj() * torch.fft.ifft2(torch.fft.fft2(m * x) * order)
        return y

    N = mr.Sense(maps, mask=mask, basis=(None,)).N
    return N, torch.randn(items, P, P, **new), plain


def basis(items, P, coils, rank, own=False):
    """Images in the coefficients of a temporal basis of 32 times, each time with lines
    of its own.  ``own``: slices with a set of maps each, else contrasts of one slice.
    """
    new = dict(dtype=torch.complex64, device="cuda")
    maps = torch.randn(coils, items if own else 1, P, P, **new)
    B = torch.linalg.qr(torch.randn(32, rank, device="cuda"))[0].T.contiguous()
    mask = (torch.rand(32, items, P, 1, device="cuda") < 0.2).float()
    wide = (coils, rank, items, P, P)
    table = torch.einsum("it,jt,t...->ij...", B, B, mask)

    def plain(x):
        y = torch.zeros_like(x)
        for m in maps:
            k = torch.fft.fft2(m * x)
            k = torch.einsum("ij...,j...->i...", order, k)
            y += m.conj() * torch.fft.ifft2(k)
        return y

    order = torch.fft.ifftshift(table, -2).to(torch.complex64)
    x = torch.randn(rank, items, P, P, **new)
    if not own and items == 1:  # as `mr.Sense` makes it
        N = mr.Sense(maps[:, 0], mask=mask[:, 0], basis=B).N
        return N, x[:, 0], lambda x: plain(x[:, None])[:, 0]
    if not own:
        return mr.Sense(maps[:, 0], mask=mask, basis=(B, None)).N, x, plain
    C = mr.Coils(maps[:, None], wide[1:])
    F = mr.FFT(wide, axes=(3, 4))
    packed = torch.stack([table[i, j] for j in range(rank) for i in range(j + 1)])
    K = mr.Mix(packed.expand(-1, *wide[2:]), wide, axis=1, packed=True)
    return C.H @ F.H @ K @ F @ C, x, plain


def stacked(items, P, coils, rank):
    return basis(items, P, coils, rank, own=True)


def lines(items, P, coils, _):
    """bench/cases.py, cg-lines: a volume of P x P phase encodes, its readout of ITEMS
    places last in memory."""
    new = dict(dtype=torch.complex64, device="cuda")
    maps = torch.randn(coils, P, P, items, **new)
    mask = (torch.rand(P, P, 1, device="cuda") < 0.4).float()

    def plain(x):
        order = torch.fft.ifftshift(mask, (0, 1))
        y = torch.zeros_like(x)
        for m in maps:
            k = torch.fft.fft2(m * x, dim=(0, 1)) * order
            y += m.conj() * torch.fft.ifft2(k, dim=(0, 1))
        return y

    return mr.Sense(maps, mask=mask).N, torch.randn(P, P, items, **new), plain


def problem(kind, items, P, coils, rank=4):
    torch.manual_seed(0)
    if kind in ("subspace", "volume", "cine", "lines", "basis", "stacked"):
        return globals()[kind](items, P, coils, rank)
    new = dict(dtype=torch.complex64, device="cuda")
    image, N = (items, P, P), 2 * P if kind == "filled" else P
    wide = (coils, items, N, N)
    maps = torch.randn(coils, *image, **new)
    weight = (torch.rand(N, N, device="cuda") < 0.3).float()
    C = mr.Coils(maps, image)
    F = mr.FFT(wide, axes=(2, 3), centred=kind != "filled")
    K = mr.Diagonal(weight, wide)
    if kind == "filled":
        Z = Pad((coils, *image), wide, corner=True)
        op = C.H @ Z.H @ F.H @ K @ F @ Z @ C
    else:
        op = C.H @ F.H @ K @ F @ C

    # The signs of a centred transform cancel but for the pattern's order.
    order = weight if kind == "filled" else torch.fft.ifftshift(weight, (-2, -1))

    def plain(x):
        y = torch.zeros_like(x)
        for m in maps:
            k = torch.fft.fft2(m * x, s=(N, N), norm="ortho").mul_(order)
            y += m.conj() * torch.fft.ifft2(k, norm="ortho")[..., :P, :P]
        return y

    return op, torch.randn(image, **new), plain


def used():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def again(op, x, times):
    """So many products in a row, each the same to the last bit: a block that read a
    plane before its neighbours had written it would show, however rarely."""
    want, wrong = op(x), torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(times):
        wrong += (torch.view_as_real(op(x)) != torch.view_as_real(want)).any()
    print(f"  {int(wrong)} of {times} products differ", flush=True)


def main():
    kind, (items, P, coils, *rank) = sys.argv[1], map(int, sys.argv[2:])
    op, x, plain = problem(kind, items, P, coils, *rank)
    want = plain(x)
    torch.cuda.empty_cache()
    held, card = torch.cuda.memory_allocated() - want.numel() * 8, used()
    y = op(x)
    off = float((y - want).norm() / want.norm())
    del y, want
    torch.cuda.reset_peak_memory_stats()  # without the comparison above
    best, turns = float("inf"), 1
    for _ in range(10):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(turns):
            op(x)
        torch.cuda.synchronize()
        spent = time.perf_counter() - start
        best, turns = min(best, spent / turns), max(3, min(100, int(0.05 / spent) + 1))
    peak = (torch.cuda.max_memory_allocated() - held) / 2**20 - x.numel() * 8 / 2**20
    if "MRLANG_AGAIN" in os.environ:
        again(op, x, int(os.environ["MRLANG_AGAIN"]))
    way = "chosen" if "MRLANG_LINES" not in os.environ else "planes"
    way = "lines" if os.environ.get("MRLANG_PLANES") == "0" else way
    print(
        f"{kind:7} {items:4} x {P}^2 {coils:3} coils {way:7} {1e3 * best:8.2f} ms"
        f" {peak:6.0f} MiB ({used() - card:5.0f} on the card), off by {off:.1e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
