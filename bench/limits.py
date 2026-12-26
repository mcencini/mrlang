"""How far reconstructions on an A40 are from what the card's memory allows.

    PYTHONPATH=src python bench/limits.py [--markdown] [--write]

Three times for each case, of which only the last is a measurement:

- *least*: every number that is needed is brought from the card's memory once, and a
  result written once.  A transform whose data do not fit the last cache also has to
  leave them in memory once on the way there and once on the way back: with M numbers in
  the cache, two trips reach M^2 (Hong and Kung 1981, Aggarwal and Vitter 1988).  So a
  normal operator takes one trip where the transforms fit and three where they do not.
  What the line kernels move beyond that goes at the speed of the cache.
- *passes*: the bytes that the kernels move which run today, as the planner counts them
  (runtime/common/counts.h), by the same speed.
- *took*: the time on record, with its peak memory (of a call + what the operator keeps)
  and where it was written down.

The speed is the one the card's probe reached, two reads and a write (machines.h, 553
GB/s; bench/card_speed.py measures 525 to 591, the data sheet has 696).
The times are lower limits for complex64 images and maps
in full: other numbers (halves, coils as k-space kernels) or fewer iterations move them.
Nothing runs on a card here; only shapes are counted.
"""

import argparse
import functools
import json
import math
import pathlib
import sys
from dataclasses import dataclass

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tools"))
import cost_cases  # noqa: E402
from mrlang import _choices, _counts, _layout, _runtime  # noqa: E402
from mrlang._linop import FFT, Coils, Diagonal, Mix, Pad, Sampling  # noqa: E402

A40 = _choices.MACHINES["NVIDIA A40"]
#: Operations a second of transforms that stay in registers: 4000e9 points x log2 n at
#: length 256, of 5 each (3277e9 at 512; bench/transform_alone, 6489494a).  The data
#: sheet has 37.4e12.
ARITHMETIC = 20e12
#: Bytes a second of the last cache, copied (bench/card_speed.py, 3 to 6 MiB).
CACHE = 3.2e12
PROCESSORS = 84  # of an A40
#: The round (bench/rounds) whose times the table has.
ROUND = "12a0943"
#: Cases without a row there, by the same names (regular-undersampling.md).
TIMED = {
    "adjoint-lines-4x240x240-c12": dict(ms=0.18, peak_mib=376, held_mib=0, commit="")
}
COMPLEX = 8
MIB = 2**20
#: Masks, functions and matrices.
REST = (Sampling, Mix, Diagonal)


@functools.cache
def newest() -> dict[str, dict]:
    """A round of bench/round.py on the A40, by case."""
    text = pathlib.Path(__file__).with_name("rounds") / f"{ROUND}.jsonl"
    rows = map(json.loads, text.read_text().splitlines())
    return {r["case"]: r for r in rows if "ms" in r}


@dataclass
class Case:
    name: str
    op: object  # the normal operator, or None
    took: float | None  # ms, None if it was never timed
    peak: float | str  # MiB beside the data
    least_memory: float | None  # MiB, counted in the same way
    source: str
    way: str = "lines"  # what ran
    times: int = 1  # products an iteration
    vectors: float = 0  # images a solver moves beside its products, at the least
    image: float = 0  # MiB of an image, where there is no operator
    moves: float = 0  # bytes of today's passes, where there is no operator
    # Its name in the benchmark of every merge (bench/cases.py), whose time and memory
    # (`ROUND`; a call's + what the operator keeps) take the place of those above.
    round: str = ""
    made: bool = False  # maps are made from their k-space kernels on the way, not read

    def __post_init__(self):
        now = newest().get(self.round)
        if now:
            self.took, self.source = round(now["ms"], 1), f"round {now['commit']}"
            self.peak = f"{now['peak_mib']:.0f} + {now['held_mib']:.0f}"

    def least_ms(self) -> float:
        """Its bytes at full speed, or its arithmetic where that takes longer."""
        if self.op is None:
            return self.vectors * self.image * MIB / A40.memory * 1e3
        one, trips, _ = least(self.op)
        if self.made:
            one -= bytes_of(self.op, Coils) * (1 if trips == 1 else 2)
        total = one + self.vectors * COMPLEX * math.prod(self.op.ishape)
        cached = max(0.0, today(self.op, "lines") - one)
        moves = total / A40.memory + cached / CACHE
        return self.times * 1e3 * max(moves, arithmetic(self.op) / ARITHMETIC)


def bytes_of(op, kind) -> float:
    """The arrays of a kind of factor, each once."""
    held = {}
    for f in op._factors():
        g, _ = _counts._inner(f)
        if isinstance(g, kind):
            w = _counts._weights(g)
            held[g.oshape, w.dtype] = w.numel() * w.element_size()
    return sum(held.values())


def least(op) -> tuple[float, int, float]:
    """Bytes a normal operator cannot do without, its trips over the data, and the bytes
    that wait between two of them."""
    factors = [_counts._inner(f)[0] for f in reversed(op._factors())]
    maps = bytes_of(op, Coils)
    others = bytes_of(op, REST)
    image = COMPLEX * math.prod(op.ishape)
    transform = next((f for f in factors if isinstance(f, FFT)), None)
    if transform is None or any(type(f).__name__ == "Fold" for f in factors):
        return 2 * image + maps + others, 1, 0.0  # short lines, or none
    shape = transform.ishape
    pad = next((f for f in factors if isinstance(f, Pad)), None)
    mixed = next((f.ishape[f.axis] for f in factors if isinstance(f, Mix)), 1)
    # What waits between two trips: one axis at its full length, the others as given.
    given = pad.ishape if pad is not None else shape
    longer = min(shape[a] / given[a] for a in transform.axes)
    one = COMPLEX * math.prod(given[a] for a in transform.axes) * longer * mixed
    if one <= A40.holds:  # of a coil and an image, with all its coefficients
        return 2 * image + maps + others, 1, 0.0
    waits = COMPLEX * math.prod(given) * longer
    return 2 * image + 2 * maps + others + 2 * 2 * waits, 3, waits


def today(op, way: str) -> float:
    """Bytes of today's kernels; ``planes``: slices stay in the cache where they can."""
    if way == "planes":
        return sum(p.moved for p in _counts.lines(op, PROCESSORS))
    return sum(p.moved for p in getattr(_counts, way)(op))


def arithmetic(op) -> float:
    """Operations: 5 N log2 N for a transform, 8 for a product and its sum."""
    ps = _counts.lines(op)
    return sum(5 * p.work + 8 * p.points for p in ps)


def record(case, shape, coils, **more):
    return cost_cases.made({"case": case, "shape": shape, "coils": coils} | more)


def lines_of_a_volume(n, coils):
    """Cartesian, the pattern alike along the readout: transforms in the plane only."""
    shape = (coils, *n)
    of = cost_cases._of
    first = [Coils(of(shape), n), FFT(shape, axes=(2, 3))]
    return cost_cases._around(first, [Diagonal(of(n[1:], torch.float32), shape)])


def shuffled_lines(n, coils, rank):
    """The same with a temporal basis: a small matrix at every point of the plane."""
    shape = (coils, rank, *n)
    maps = cost_cases._of((coils, 1, *n))
    matrix = cost_cases._of((rank * (rank + 1) // 2, *n[:2], 1), torch.float32)
    first = [Coils(maps, shape[1:]), FFT(shape, axes=(2, 3), centred=False)]
    return cost_cases._around(first, [_layout._LineMix(matrix, shape)])


def toeplitz(n, coils, rank=1):
    long = tuple(_runtime.line_length(2 * k - 1) for k in n)
    return cost_cases.convolution(coils, rank, n, long, 0, torch.bfloat16)


def cases() -> list[Case]:
    n256, n192, epi = (256,) * 3, (192,) * 3, (32, 432, 496)
    random = record("cartesian", n256, 8)
    lines, smaller = lines_of_a_volume(n256, 8), lines_of_a_volume(n192, 8)
    radial, less, four = toeplitz(n256, 4), toeplitz(n192, 4), toeplitz(n192, 4, 4)
    regular = record("regular", epi, 12, every=(4, 2), pf=0.75, variant="short")
    basis, grid = shuffled_lines(n192, 8, 4), record("igrog", n256, 6, rank=4)
    six, large = toeplitz(n192, 6, 4), toeplitz(n256, 4, 4)
    volume, small = (COMPLEX * math.prod(n) / MIB for n in (n256, n192))
    log, road, solve = "bench/timings.jsonl ", "compiler-roadmap.md", "solvers.md"
    run = "ca4b9fe0, limits.md"
    rules, fitted = "rules-in-mlir.md (PR 117)", "tuning, sixth run"
    return [
        Case("A.N, Cartesian, random points, 256^3, 8 coils",
             random, 32.6, 392, added(random, 8), log + "89a97d1",
             round="normal-points-256x256x256-c8"),
        Case("A.N, radial, 256^3, 4 coils",
             radial, 33.4, 1182, added(radial, 4), rules,
             round="normal-radial-256x256x256-c4"),
        Case("A.N, radial, 192^3, 4 coils", less, 16.0, 502, added(less, 4), rules),
        Case("A.N, radial, rank 4, 192^3, 4 coils",
             four, 67.6, 1296, added(four, 4), fitted,
             round="normal-radial-192x192x192-c4-r4"),
        Case("A.N, EPI 32x432x496, 4 x 2, 12 coils",
             regular, 4.26, 56, added(regular, 12), log + "3307da73 (PR 123)",
             round="normal-epi-32x432x496-c12"),
        # Solves that fall apart along an axis need the vectors of a part, and x whole.
        Case("CG iteration, Cartesian lines, 256^3, 8 coils",
             lines, 30.5, 320, volume, run, "planes", vectors=6,
             round="cg-lines-256x256x256-c8"),
        Case("CG iteration, stack of stars, rank 4, 128 x 256^2, 6 coils",
             toeplitz(n256[1:], 6, 4), 69.6, 736, 2 * volume, road, times=128,
             vectors=6, round="cg-stack-128x256x256-c6-r4"),
        Case("FISTA iteration, wavelets in the plane, the same data",
             lines, 31.3, 322, volume, run, "planes", vectors=2,
             round="fista-wavelet-lines-256x256x256-c8"),
        # x, r, p, K p, and the three differences in half precision.
        Case("ADMM iteration, TV, 10 CG steps, 192^3, 8 coils",
             smaller, 109.0, 312, 5.5 * small, solve + " 2026-12-25", "planes",
             times=10, vectors=6.8, round="admm-tv-lines-192x192x192-c8"),
        Case("wavelet FISTA step without an encoding, 4 x 256^3",
             None, 16.0, 1604, 8 * volume, rules, vectors=4, image=4 * volume),
        Case("low rank step, one grid of 8^3, 4 x 256^3",
             None, 5.1, 0, 0, solve + " (PR 117)", vectors=2, image=4 * volume),
        Case("low rank step, all blocks of 8^3, 4 x 256^3",
             None, 36.0, 154, 0, solve + " (PR 117)", vectors=2, image=4 * volume),
        Case("CG iteration, EPI 32x432x496, 4 x 2, 12 coils",
             regular, 5.8, 314, None, run, vectors=6,
             round="cg-epi-32x432x496-c12"),
        # Blocks of 8 places with all coefficients, 9 MiB, leave the cache: the image
        # waits once more between the product and the prior.
        Case("FISTA iteration, low rank, lines, rank 4, 192^3, 8 coils as kernels",
             basis, 35.3, 656, 8 * small, solve, vectors=4, made=True,
             round="fista-llr-lines-192x192x192-c8-r4-k24"),
        Case("CG iteration, radial, rank 4, 192^3, 6 coils as kernels, in 1 GiB",
             six, 169.7, 594, None, solve, vectors=6, made=True,
             round="cg-radial-192x192x192-c6-r4-k24-in1G"),
        Case("ADMM iteration, low rank, 6 CG steps, iGROG, rank 4, 256^3, 6 coils "
             "as kernels", grid, 720, 5776, None, "161d093, whole card", "callbacks",
             times=6, vectors=6.7, made=True),
        Case("FISTA iteration, wavelets, radial, rank 4, 256^3, 4 coils",
             large, None, "", None, "not timed", vectors=4),
        *shots(),
        *signal_models(),
    ]  # fmt: skip


#: Curves that hold exp(-t R) and t exp(-t R) at the 40 times of the T1 fit for every R
#: from 0 up, within 8.5e-4: less than its gridding is off.
CURVES = 7


def shots() -> list[Case]:
    """`A.N` with a pose for each of 3 shots, coils at rest, 32 x 432 x 496, 12 coils,
    by hand.

    The least: a turn is one of planes, (z, y), then (y, x), then (z, y) again, and
    planes stay in the cache.  The last of them, the coils, the transforms along the
    phase encodes and the way back to there are one trip.  That makes five trips a
    shot, with one reading of the image and one writing of the answer for all shots, and
    the maps read once.  Each coil's planes wait four times in the cache."""
    image, coils, count = COMPLEX * 32 * 432 * 496, 12, 3
    slow = image * (coils + 2 + count * 8)
    cached = image * coils * count * 4
    needed = (slow + cached * A40.memory / CACHE) / MIB

    def case(lines, took, peak, source) -> Case:
        name = f"A.N, 3 shots with a pose each, {lines} lines, 32x432x496, 12 coils"
        beside = dict(vectors=1, image=needed)
        return Case(f"{name} (by hand)", None, took, peak, None, source, **beside)

    return [
        case("regular", 24.0, 131, "motion.md"),
        case("random", 53.0, 157, "motion.md (PR 117)"),
    ]


def signal_models() -> list[Case]:
    """J^H E^H E J of the T1 fit of a volume (src/tests/bench_volume_t1.py): 40 images,
    8 coils, 400 spokes an image, gridded on 1.25 times the size; and its last Newton
    step, 5 such products and their right-hand side.  Counted from the kernels, as the
    planner does not count gridding.

    The least: planes of the grid in the cache, so that a transform's data wait once on
    the way there and once back, but for the corners that no spoke reaches.  Coil maps
    from their kernels and the model's curves are made on the way."""
    points, images, coils, up = 192**3, 40, 8, 1.25
    waits = 4 * COMPLEX * up**2 * math.pi / 4  # bytes a voxel, for an image and coil
    # Today, `_CoilByCoil` with four images at a time: three maps, a coil's and its
    # change, the model's maps, and the images; back also the four sums.
    held, some = (3 + 1 + 1 + 2) * COMPLEX + 4, 4
    model = (held / some + COMPLEX) + ((held - 32 + 2 * 32) / some + COMPLEX)
    # Two trips each way (runtime/cuda/nufft_trips.cuh) with the image on their outer
    # side; samples touch 0.205 of the grid's units of 32 bytes.  Written, read off, set
    # to zero, spread (read and written), read.
    touched = 0.205 * COMPLEX * up**3
    gridded = 2 * COMPLEX + 4 * COMPLEX * up**2 + 6 * touched
    each = points * coils

    def case(name, times, curves, moves, took, source, peak=922) -> Case:
        needed = times * curves * each * waits / MIB
        beside = dict(vectors=1, image=needed, moves=times * moves)
        return Case(name, None, took, peak, None, source, **beside)

    now = images * each * (model + gridded)
    title = "J^H A^H A J, 40 images, 8 coils, 192^3"
    return [
        case(f"{title} (by hand)", 1, images, now, 1130, "models thread, 2026-12-26"),
        case(
            f"{title}, {CURVES} transforms a coil (by hand)",
            *(1, CURVES, now * CURVES / images, 434, "runs/few, 2026-12-26", 908),
        ),
        case(
            "Newton step of it, 5 products (by hand)",
            *(6, images, now, 6800, "models thread, 2026-12-26"),
        ),
    ]


def added(op, coils) -> float:
    """MiB beside the data: the answer, and what waits for one coil between trips."""
    waits = (least(op)[2] / coils) if least(op)[1] > 1 else 0.0
    return (COMPLEX * math.prod(op.ishape) + waits) / MIB


def by_bytes() -> dict[str, float]:
    """Least ms of cases of bench/cases.py that the table does not have, wave and
    the ramps by hand from the bytes they need."""
    of, frames, plane = cost_cases._of, 20, (384, 384)
    image, shape = (frames, *plane), (8, frames, *plane)
    # The pattern is alike along the readout, where the transforms cancel.
    first = [Coils(of((8, *plane)), image), FFT(shape, axes=(2,))]
    lines = Diagonal(of((frames, plane[0], 1), torch.float32), shape)
    cine = Case("", cost_cases._around(first, [lines]), 0, 0, None, "")

    # Wave: a readout three times as long, and the PSF, which has to come between its
    # transform and the others.  So all of that length waits, there and back.  What
    # stays in the cache is not counted.
    points, coils = 64 * 256 * 256, 8
    held = COMPLEX * (2 + 2 * coils + 3) + 3 * 4  # x and y, maps twice, PSF, mask
    wave = points * (held + 2 * 2 * coils * 3 * COMPLEX)

    # Ramp: twice the samples in, a line out, 1296 lines, 12 coils.  The matrix, 0.8 ms
    # of arithmetic if it is applied as such, is not a limit: a transform could do it.
    ramp = 12 * 1296 * 496 * 3 * COMPLEX

    # iGROG with coils as kernels: the maps are made on the way, not read.
    grid = Case("", record("igrog", (256,) * 3, 6, rank=4), 0, 0, None, "")

    # Lines of 4 slices excited together to their images, every third line, 7/8:
    # the lines, the maps, the images.
    lines, slices = 12 * 70 * 240 * COMPLEX, 4 * 240 * 240 * COMPLEX
    together = lines + (12 + 1) * slices

    speed = 1e3 / A40.memory
    maps = 2 * bytes_of(grid.op, Coils) * speed
    return {
        "normal-cine-20x384x384-c8": cine.least_ms(),
        "normal-wave-64x256x256-c8": wave * speed,
        "ramp-epi-32x432x496-c12": ramp * speed,
        "normal-igrog-256x256x256-c6-r4-k24": grid.least_ms() - maps,
        "adjoint-lines-4x240x240-c12": together * speed,
    }


def write():
    """The least of the cases that every merge is timed on, for bench/round.py."""
    rows = [
        {"case": c.round, "least_ms": round(c.least_ms(), 2)}
        | ({} if c.least_memory is None else {"least_mib": round(c.least_memory)})
        for c in cases()
        if c.round
    ]
    rows += [
        {"case": k, "least_ms": round(v, 2)}
        for k, v in by_bytes().items()
        if k not in TIMED
    ]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    pathlib.Path(__file__).with_suffix(".jsonl").write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--write", action="store_true", help="bench/limits.jsonl")
    a = p.parse_args()
    if a.write:
        return write()
    head = ("case", "least ms", "arithmetic ms", "trips", "passes ms", "took ms",
            "took / least", "took / passes", "peak MiB", "least MiB",
            "from")  # fmt: skip
    rows = []
    for c in cases():
        trips, work, now, low = 1, 0.0, None, c.least_ms()
        if c.op is None:
            now = c.moves or None
            trips = 3 if c.moves else 1
        else:
            trips = least(c.op)[1]
            beside = c.vectors * COMPLEX * math.prod(c.op.ishape)
            now = c.times * (today(c.op, c.way) + beside)
            work = c.times * arithmetic(c.op)
        ms = 1e3 / A40.memory
        rows.append((
            c.name, f"{low:.1f}", f"{work / ARITHMETIC * 1e3:.1f}" if work else "",
            trips,
            "" if now is None else f"{now * ms:.1f}", c.took or "",
            f"{c.took / low:.1f}" if c.took else "",
            f"{c.took / (now * ms):.2f}" if now and c.took else "", c.peak,
            "" if c.least_memory is None else f"{c.least_memory:.0f}", c.source,
        ))  # fmt: skip
    for name, low in by_bytes().items():
        now = newest().get(name) or TIMED[name]
        rows.append((
            name, f"{low:.1f}", "", "", "", round(now["ms"], 1),
            f"{now['ms'] / low:.1f}", "",
            f"{now['peak_mib']:.0f} + {now['held_mib']:.0f}", "",
            f"round {now['commit']}" if now["commit"] else "whole card",
        ))  # fmt: skip
    if a.markdown:
        print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows if a.markdown else [head, *rows]:
        line = " | ".join(map(str, r))
        print(f"| {line} |" if a.markdown else line)


if __name__ == "__main__":
    main()
