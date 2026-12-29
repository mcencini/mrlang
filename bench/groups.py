"""What is left of the kernels written by hand, group by group: each against the general
passes (compose.h, any.cu), in one run.

    python bench/groups.py --device cuda --size 256 [--only lines] [--json out.jsonl]

``by hand``: what mrlang takes without the passes (``MRLANG_COMPOSED=0``).
``passes``: the same product put together from them, as it is given or in the form that
mrlang gives it for a kernel (short transforms, acquired lines), whichever is faster.
Where the rules refuse both, all ways that are listed are tried and the fastest is
named; without any, the reason is printed: that group lacks a pass, not speed.
Time of one application, the median of ``--repeat``, both ways in turns, and the memory
at the highest beside image, maps and data (a card's; 0 on a processor: not measured).
Images are compared with those by hand.

Not here: volumes that move (their kernels are not reached by a product).
"""

import argparse
import gc
import json
import os
import time

import mrlang as mr
import torch
from mrlang import _composed, _lattice


def _cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def _mask(*shape, seed=0, share=0.4):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*shape, generator=g) < share).float()


def _basis(rank: int, frames: int):
    q = torch.linalg.qr(torch.randn(frames, rank, generator=torch.Generator()))[0]
    return q.T.contiguous()


def _lattice_of(y: int, x: int, ry: int, rx: int, shift: int = 0, first: int = 0):
    """Every ``ry``-th line and ``rx``-th partition, ``shift`` further at each line."""
    j, i = torch.arange(y)[:, None], torch.arange(x)[None]
    return ((j % ry == 0) & ((i - j // ry * shift) % rx == 0) & (j >= first)).float()


def fourier(n, coils, on):
    """lines, plane, cube, chain, middle, callbacks"""
    plane, volume = (2 * n, 2 * n), (n, n, n)
    both = "N", "A", "AH"
    yield "a plane", mr.Sense(on(_cplx(coils, *plane)), mask=on(_mask(*plane))), both
    maps = on(_cplx(coils, *volume))
    yield "a volume", mr.Sense(maps, mask=on(_mask(*volume))), both
    b, c = on(_cplx(4, 1, 1, n)), on(_cplx(4, *volume))
    A = mr.Sense(maps, mask=on(_mask(1, n, n)))
    yield "a volume, field map", mr.Segmented(A, b, c, form="basis"), ("N",)
    slices = on(_cplx(coils, n // 8, n, n))
    A = mr.Sense(slices, mask=on(_mask(16, 1, n, n)), basis=on(_basis(4, 16)))
    yield "slices, basis of 4", A, ("N",)


def folds(n, coils, on):
    """fold.cuh"""
    m = n - n % 12
    cases = [
        ("2 x 2", n, _lattice_of(n, n, 2, 2)),
        ("2 x 2 shifted", n, _lattice_of(n, n, 2, 2, 1)),
        ("3 x 2", m, _lattice_of(m, n, 3, 2)),
        ("2 x 2, partial Fourier", n, _lattice_of(n, n, 2, 2, 0, n * 3 // 8)),
    ]
    for name, y, mask in cases:
        maps = on(_cplx(coils, n, y, n))
        yield f"regular {name}", mr.Sense(maps, mask=on(mask[None])), ("N", "A", "AH")


def alike(n, coils, on):
    """columns, strips, series, turned"""
    maps = on(_cplx(coils, n, n, n))
    for name, shape in (
        ("readout first", (1, n, n)),
        ("readout middle", (n, 1, n)),
        ("readout last", (n, n, 1)),
    ):
        yield f"alike, {name}", mr.Sense(maps, mask=on(_mask(*shape))), ("N",)
    basis, frames = on(_basis(4, 16)), on(_mask(16, n, n, 1))
    maps = on(_cplx(coils, n, n, n))
    yield "alike, last, basis of 4", mr.Sense(maps, mask=frames, basis=basis), ("N",)


def lines(n, coils, on):
    """acquired, lined"""
    ways = "A", "AH"
    for name, z in (("a volume", n), ("a slab of 32", 32)):
        maps = on(_cplx(coils, z, n, n))
        for share in (0.25, 0.05):
            at = _mask(z, n, seed=1, share=share).nonzero()
            A = mr.Sense(maps, positions=on(at))
            yield f"acquired lines, {name}, {share:.0%}", A, ways
    # The lines of a shot of ShotSense, before the transform along the readout.
    from mrlang import _rigid

    for name, z, rows in (("a volume", n, 0), ("a slab of 32", 32, 30)):
        C = mr.Coils(on(_cplx(coils, z, n, n)), (z, n, n))
        across = on(_cplx(rows, z)) if rows else None
        for share in (0.25, 0.03):
            at = _mask(rows or z, n, seed=1, share=share).flatten().nonzero()[:, 0]
            given = C, None, on(at.int()), on(_cplx(len(at))), across
            A, passes = _rigid._line_product(*given), _rigid._line_passes(*given)
            A.by_passes = {"A": passes, "AH": passes.H, "N": passes.H @ passes}
            what = ", matrix" if rows else ""
            yield f"a shot, {name}, {share:.0%}{what}", A, (*ways, "N")


def made(n, coils, on):
    """made, half_made"""
    volume = n, n, n
    kernels = on(_cplx(coils, 24, 24, 24))
    each = "N", "A", "AH"
    A = mr.Sense(kernels, volume, mask=on(_mask(*volume)), kernels=True)
    yield "maps from kernels", A, each
    A = mr.Sense(kernels, volume, mask=on(_mask(n, n, 1)), kernels=True)
    yield "maps from kernels, alike, last", A, ("N",)
    frames, basis = on(_mask(16, 1, n, n)), on(_basis(4, 16))
    A = mr.Sense(kernels, (4, *volume), mask=frames, basis=basis, kernels=True)
    yield "maps from kernels, basis of 4", A, ("N",)


def grid(n, coils, on):
    """grid, spokes, nufft_*, series"""
    g = torch.Generator().manual_seed(2)
    ways = "A", "AH", "N"
    turns = torch.arange(n) * 2.39996
    along = torch.linspace(-0.5, 0.5, 2 * n)[None, :, None]
    flat = along * torch.stack([turns.cos(), turns.sin()], -1)[:, None]
    A = mr.Sense(on(_cplx(coils, n, n)), traj=on(flat * n))
    yield "off the grid, a plane", A, ways
    ends = torch.nn.functional.normalize(torch.randn(16 * n, 3, generator=g), dim=-1)
    A = mr.Sense(on(_cplx(coils, n, n, n)), traj=on(along * ends[:, None] * n))
    yield "off the grid, a volume", A, ways


def real(n, coils, on):
    """real_filter"""
    from mrlang import _real_filter
    from mrlang._linop import RealPairs

    k = [torch.fft.fftfreq(n) for _ in range(3)]
    h = sum(a**2 for a in torch.meshgrid(*k, indexing="ij")).float()
    F = mr.FFT((n, n, n), (0, 1, 2), centred=False)
    R = RealPairs((n, n, n))
    N = F.H @ mr.Diagonal(on(h), F.oshape) @ F
    A = R.H @ N @ R
    A.by_hand = _real_filter.of(N, R, on(h).device) or A  # as a solver takes it
    yield "a filter of a real volume", A, ("A",)


GROUPS = {f.__name__: f for f in (fourier, folds, alike, lines, made, grid, real)}


class _Clock:
    def __init__(self, card: bool, repeat: int) -> None:
        self.card, self.repeat = card, repeat

    def once(self, run, x) -> float:
        start = time.perf_counter()
        y = run(x)
        if self.card:
            torch.cuda.synchronize()
        del y
        return 1e3 * (time.perf_counter() - start)

    def peak(self, run, x):
        """The output, and MiB at the highest beside what was held."""
        run(x)
        gc.collect()
        if not self.card:
            return run(x), 0.0
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = run(x)
        return y, (torch.cuda.max_memory_allocated() - before) / 2**20

    def turns(self, *runs) -> list[float]:
        """The median of each, one after the other in every round."""
        took = [[run() for run in runs] for _ in range(self.repeat)]
        return [sorted(t)[self.repeat // 2] for t in zip(*took, strict=True)]


def _shot_by_hand(op):
    """The kernel that ShotSense takes for a shot's lines (lined.cuh)."""
    from mrlang import _rigid

    def run(x):
        out = torch.empty(op.oshape, dtype=x.dtype, device=x.device)
        if not _rigid._written(op, x, out):
            raise RuntimeError("no kernel by hand")
        return out

    return run


def _by_hand(op):
    def run(x):
        os.environ["MRLANG_COMPOSED"] = "0"
        try:
            return op(x)
        finally:
            del os.environ["MRLANG_COMPOSED"]

    return run


def compared(op, given, device, clock) -> dict:
    """``op`` without the passes, and ``given``, forms of it, by them."""
    x = _cplx(*op.ishape, seed=3).to(device)
    hand = _by_hand(getattr(op, "by_hand", op))
    want, held = clock.peak(hand, x)
    out, found, why = {}, [], []
    for form in given:
        made = _composed.composed(form, device)
        if isinstance(made, str):
            why.append(made)
            # The rules do not take what no card has measured yet, but it is listed.
            listed = _composed.ways(form, device, lacking=False)
            found += [(n, w) for n, w in listed.items() if not isinstance(w, str)]
        else:
            found.append(("", made))
    if not found:
        out["hand_ms"] = clock.turns(lambda: clock.once(hand, x))[0]
        return out | {"hand_mib": held, "why": " / ".join(dict.fromkeys(why))}
    best, each = None, {}
    for name, made in found:
        got, work = clock.peak(made._apply_native, x)
        off = float((got.reshape(want.shape) - want).norm() / want.norm())
        del got
        a, b = clock.turns(
            lambda: clock.once(hand, x),
            lambda made=made: clock.once(made._apply_native, x),
        )
        this = {"hand_ms": a, "hand_mib": held, "ms": b, "mib": work}
        this |= {"passes": made.passes, "off": off, "name": name}
        each[name] = b, work
        if best is None or b / a < best["ms"] / best["hand_ms"]:
            best = this
    return out | best | ({"ways": each} if len(each) > 1 else {})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--repeat", type=int, default=11)
    p.add_argument("--only", default="", help=f"groups, of {', '.join(GROUPS)}")
    p.add_argument("--json", default="", help="a file that gets a line for each case")
    args = p.parse_args()
    card = args.device == "cuda"
    device = torch.device("cuda", torch.cuda.current_device()) if card else "cpu"
    device, clock = torch.device(device), _Clock(card, args.repeat)
    print(mr.__file__, f"{args.size} cubed, {args.coils} coils")
    for group in args.only.split(",") if args.only else GROUPS:
        print(f"\n{group}: {GROUPS[group].__doc__}")
        cases = GROUPS[group](args.size, args.coils, lambda t: t.to(device))
        for name, A, ways in cases:
            all_ways = {"N": lambda A=A: A.N, "A": lambda A=A: A, "AH": lambda A=A: A.H}
            ops = {way: all_ways[way]() for way in ways}
            for way, op in ops.items():
                row = {"group": group, "case": name, "way": way, "size": args.size}
                try:
                    short = _lattice.stand_in(op, device)
                    forms = [op] if short is op else [short, op]
                    if hasattr(A, "by_passes"):
                        forms = [A.by_passes[way]]
                        op.by_hand = _shot_by_hand(op)
                    row |= compared(op, forms, device, clock)
                except Exception as e:  # the next case is worth a run
                    row["why"] = f"stopped: {type(e).__name__}: {e}"[:300]
                text = f"  {name:34} {way:2} "
                if "hand_ms" in row:
                    text += f"by hand {row['hand_ms']:8.2f} ms "
                    text += f"{row['hand_mib']:6.0f} MiB   "
                if "ms" in row:
                    more = 100 * (row["ms"] / row["hand_ms"] - 1)
                    text += f"passes {row['ms']:8.2f} ms {row['mib']:6.0f} MiB "
                    text += f"({row['passes']}, {more:+.0f} %)  {row['off']:.0e} apart"
                    text += f"  {row['name']}" if row["name"] else ""
                else:
                    text += f"no passes: {row['why']}"
                print(text, flush=True)
                if args.json:
                    with open(args.json, "a") as f:
                        f.write(json.dumps(row) + "\n")
            del ops
        gc.collect()


if __name__ == "__main__":
    main()
