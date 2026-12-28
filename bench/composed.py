"""Products that no kernel takes, put together from passes (compose.h), against the
kernels of their parts; and what the general passes cost beside a kernel that was
compiled for its product.

    python bench/composed.py --device cuda --size 192

``parts``: as without them (``MRLANG_COMPOSED=0``); ``passes``: put together.  Time of
one normal operator, the least of ``--repeat``, and on a card the memory beside image
and maps.
"""

import argparse
import os
import time

import mrlang as mr
import torch
from mrlang import _apply, _composed, _lattice


def cases(n: int, coils: int, device):
    """Names and encodings, planes of ``2 n`` and volumes of ``n``."""
    g = torch.Generator().manual_seed(0)

    def cplx(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)

    def mask(*shape):
        return (torch.rand(*shape, generator=g) < 0.4).float().to(device)

    plane, volume = (2 * n, 2 * n), (n // 2, n, n)
    wide = 2 * n * 5 // 4
    b2, c2 = cplx(4, 2 * n, wide), cplx(4, *plane)
    psf = torch.polar(torch.ones(2 * n, wide), torch.randn(2 * n, wide, generator=g))
    wave = mr.Wave(cplx(coils, *plane), wide, psf.to(device), mask=mask(2 * n, 1))
    yield "wave, field map of 4", mr.Segmented(wave, b2, c2, form="basis")
    psf = torch.polar(torch.ones(n, n + 32), torch.randn(n, n + 32, generator=g))
    psf = psf[None].expand(n // 2, -1, -1).contiguous().to(device)
    wave = mr.Wave(cplx(coils, *volume), n + 32, psf, mask=mask(n // 2, n, 1))
    b3, c3 = cplx(4, 1, 1, n + 32), cplx(4, *volume)
    yield "wave of a volume, field map", mr.Segmented(wave, b3, c3, form="basis")
    frames = mr.Sense(cplx(coils, *volume), mask=mask(1, n, n))
    b, c = cplx(4, 1, 1, n), cplx(4, *volume)
    yield "a volume, field map", mr.Segmented(frames, b, c, form="basis")
    # Kernels take these: the price of the general passes.
    yield "a plane", mr.Sense(cplx(coils, *plane), mask=mask(*plane))
    yield "a volume", mr.Sense(cplx(coils, *volume), mask=mask(*volume))
    basis = (
        torch.linalg.qr(torch.randn(16, 4, generator=g))[0].T.contiguous().to(device)
    )
    maps = cplx(coils, *volume)
    yield "basis of 4", mr.Sense(maps, mask=mask(16, 1, n, n), basis=basis)


def timed(run, x, repeat: int, card: bool):
    """Milliseconds and MiB."""
    run(x)
    if card:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    least = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        y = run(x)
        if card:
            torch.cuda.synchronize()
        least = min(least, time.perf_counter() - start)
    more = (torch.cuda.max_memory_allocated() - before) / 2**20 if card else 0
    return y, 1e3 * least, more


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--only", default="", help="cases with this in their name")
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    card = device.type == "cuda"
    for name, A in cases(args.size, args.coils, device):
        if args.only not in name:
            continue
        N = _lattice.stand_in(A.N, device)
        x = torch.randn(N.ishape, dtype=torch.complex64, device=device)
        os.environ["MRLANG_COMPOSED"] = "0"
        want, parts, held = timed(N, x, args.repeat, card)
        there = "one kernel" if len(_apply._plan(N, device).steps) == 1 else "in parts"
        del os.environ["MRLANG_COMPOSED"]
        made = _composed.composed(N, device)
        if isinstance(made, str):
            print(f"{name:28} no passes: {made}")
            continue
        got, passes, work = timed(made._apply_native, x, args.repeat, card)
        off = float((got - want).norm() / want.norm())
        print(
            f"{name:28} {there:10} parts {parts:8.2f} ms {held:6.0f} MiB   "
            f"passes {passes:8.2f} ms {work:6.0f} MiB ({made.passes}, "
            f"{made.work / 2**17:.0f} MiB between them)   {off:.0e} apart",
            flush=True,
        )


if __name__ == "__main__":
    main()
