"""Half-done values between the passes in 32 bits (``Packed`` in
runtime/cuda/lines/lines.cuh) against 64: a normal operator's ms and MiB beside its
operands, its distance from torch.fft, and conjugate gradients with it.

    MRLANG_WISDOM=0 MRLANG_LINES=1 MRLANG_PLANES=0 MRLANG_LINES_LIBRARY=plain.so \\
        python bench/packed_trial/run.py CASE KEEP

One case and one library a process.  KEEP: a folder for the images of conjugate
gradients; the run with ``packed.so`` is compared with those of ``plain.so``.
``python run.py names`` prints the kernels that the cases need."""

import os
import pathlib
import sys
import time

import mrlang as mr
import torch
from mrlang._linop import Pad

#: Image, coils, rank, zero-filled.  A flat image's leading size is its slices.
CASES = {
    "radial-256": ((256,) * 3, 4, 1, True),
    "radial-192-r4": ((192,) * 3, 4, 4, True),
    "points-256": ((256,) * 3, 8, 1, False),
    "points-192-r4": ((192,) * 3, 4, 4, False),
    "slab-64x256": ((64, 256, 256), 4, 4, True),
}
STEPS = 5, 10, 20, 40


def made(shape, coils, rank, zeros, device):
    """A smooth object in phase, smooth maps, and the function of a trajectory that is
    dense in the middle and has gaps outside."""
    g = torch.Generator().manual_seed(0)
    r = [torch.linspace(-1, 1, n, device=device) for n in shape]
    Z, Y, X = torch.meshgrid(*r, indexing="ij")
    x = ((X**2 + Y**2 + Z**2) < 0.8).float()
    x += 0.5 * ((X - 0.2) ** 2 + 4 * Y**2 + Z**2 < 0.1)
    x = x * torch.exp(1j * (1.5 * X + Y))
    maps = []
    for c in range(coils):
        a = torch.tensor(6.2832 * c / coils)
        far = (X - a.cos()) ** 2 + (Y - a.sin()) ** 2 + 0.5 * Z**2
        maps.append(torch.exp(1j * float(a) * X - far))
    maps = torch.stack(maps).to(torch.complex64)
    maps /= maps.abs().square().sum(0).sqrt()
    big = [2 * n if zeros else n for n in shape]
    k = [torch.fft.fftfreq(n, device=device) * 2 for n in big]
    KZ, KY, KX = torch.meshgrid(*k, indexing="ij")
    far = (KX**2 + KY**2 + KZ**2).sqrt()
    seen = (far < 1) / (far * shape[-1] / 2 + 1) ** 2
    seen *= 0.2 + torch.rand(big, generator=g).to(device)
    if rank == 1:
        return x, maps, seen
    x = torch.stack([x * torch.cos((q + 1) * Z) / (q + 1) for q in range(rank)])
    turn = torch.linalg.qr(torch.randn(rank, rank, generator=g))[0]
    across = turn @ torch.diag(torch.logspace(0, -2, rank)) @ turn.T
    table = torch.empty(rank * (rank + 1) // 2, *big, device=device)
    for hi in range(rank):
        for lo in range(hi + 1):
            more = 1 if lo == hi else 0.5 * torch.cos(7 * far + lo + hi)
            table[lo + hi * (hi + 1) // 2] = seen * float(across[lo, hi]) * more
    return x, maps, table


def normal(shape, rank, zeros, maps, table):
    coils, lead = len(maps), (rank,) if rank > 1 else ()
    image = (*lead, *shape)
    wide = (coils, *lead, *(2 * n if zeros else n for n in shape))
    axes = tuple(range(len(wide) - 3, len(wide)))
    # As mr.Sense has it: centred where nothing is filled up.  The signs cancel in the
    # normal operator, but for the order of the function.
    if not zeros:
        table = torch.fft.fftshift(table, (-3, -2, -1)).contiguous()
    A = mr.FFT(wide, axes=axes, centred=not zeros)
    if zeros:
        A = A @ Pad((coils, *image), wide, corner=True)
    A = A @ mr.Coils(maps[:, None] if rank > 1 else maps, image)
    how = dict(storage=torch.bfloat16)
    if rank > 1:
        return A.H @ mr.Mix(table, wide, axis=1, packed=True, **how) @ A
    return A.H @ mr.Diagonal(table, wide, **how) @ A


def plain(x, maps, table, rank, big):
    y = torch.zeros_like(x)
    table = table.to(torch.bfloat16).float()  # as the operator holds it
    for m in maps:
        k = torch.fft.fftn(m * x, s=big, dim=(-3, -2, -1), norm="ortho")
        if rank == 1:
            k = k * table
        else:
            out = torch.zeros_like(k)
            for a in range(rank):
                for b in range(rank):
                    hi, lo = max(a, b), min(a, b)
                    out[a] += table[lo + hi * (hi + 1) // 2] * k[b]
            k = out
        k = torch.fft.ifftn(k, dim=(-3, -2, -1), norm="ortho")
        y += m.conj() * k[(..., *(slice(n) for n in x.shape[-3:]))]
    return y


def off(a, b):
    return float((a - b).norm() / b.norm())


def solved(N, b):
    x, r = torch.zeros_like(b), b.clone()
    p, rr = r.clone(), float(r.norm() ** 2)
    for step in range(1, STEPS[-1] + 1):
        q = N(p)
        a = rr / float(torch.vdot(p.flatten(), q.flatten()).real)
        x += a * p
        r -= a * q
        new = float(r.norm() ** 2)
        p, rr = r + new / rr * p, new
        if step in STEPS:
            yield step, x


def names():
    from mrlang._apply import form
    from mrlang._compile import symbol

    for _, coils, rank, zeros in CASES.values():
        shape = (8, 8, 8)
        _, maps, table = made(shape, coils, rank, zeros, "cpu")
        N = normal(shape, rank, zeros, maps, table)
        yield symbol(
            form(N, device=torch.device("cuda"), dtype=torch.complex64)[0], True
        )


def main():
    if sys.argv[1] == "names":
        return print(*dict.fromkeys(names()))
    shape, coils, rank, zeros = CASES[sys.argv[1]]
    keep = pathlib.Path(sys.argv[2])
    library = pathlib.Path(os.environ["MRLANG_LINES_LIBRARY"]).stem
    x, maps, table = made(shape, coils, rank, zeros, "cuda")
    N = normal(shape, rank, zeros, maps, table)
    N(x)
    torch.cuda.synchronize()
    free = torch.cuda.mem_get_info()[0]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    held, times = torch.cuda.memory_allocated(), []
    for _ in range(12):
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = N(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    peak = (torch.cuda.max_memory_allocated() - held) >> 20
    card = (torch.cuda.mem_get_info()[1] - free) >> 20
    big = tuple(table.shape[-3:])
    wrong = off(y, plain(x, maps, table, rank, big))
    print(
        f"{sys.argv[1]} {library}: {times[6]:.2f} ms (least {times[0]:.2f}), "
        f"{peak} MiB, card {card} MiB, off torch.fft {wrong:.1e}",
        flush=True,
    )
    print(N.plan().__str__().splitlines()[-1][:160], flush=True)
    b = plain(x, maps, table, rank, big)
    for step, z in solved(N, b):
        at = keep / f"{sys.argv[1]}-{step}.pt"
        line = f"  {step} steps: off the object {off(z, x):.4f}"
        if library == "plain":
            torch.save(z.cpu(), at)
        else:
            line += f", off float32 {off(z, torch.load(at).cuda()):.1e}"
        print(line, flush=True)


main()
