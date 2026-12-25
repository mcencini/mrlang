"""What an operator does to memory, counted from its factors.

The compiler's choices need one measure that holds for any composition, not a
formula per kind of scan.  An operator is a chain of factors: transforms,
and between them factors that work point by point and are fused into one loop.
Walking the chain gives its passes over memory, each with

- the bytes it reads and writes, with those of the maps and functions in it,
- the work of the transforms in it (points times log2 of the length),
- the data in flight, which says whether it stays in the last cache,
- the calls that start it (kernel launches on a card).

There are two ways to run a chain, and so two walks:

- *plain* kernels: a library transform over all its axes, and a loop of our
  own for the factors between two of them;
- *line* kernels: a pass per axis, transform inside.  The factors between two
  transforms sit in the pass beside them, lines known to be zero are left
  out, and a transform that is undone on the other side of a pointwise factor
  shares its pass.

This is Halide's division of labour (src/autoschedulers/adams2019,
``cost_model_generator.cpp``): counted features of each stage, multiplied by
positive coefficients that are fitted to timings.  There a small network sets
the coefficients per stage; here they are a handful of numbers a machine can
be asked for (``_machine.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

COMPLEX = 8


@dataclass(frozen=True)
class Pass:
    moved: float  # bytes read and written
    work: float  # points x log2(length) of transforms
    flight: float  # bytes of the volumes one call works on
    calls: int  # launches
    library: bool  # the transform is the library's
    apart: bool = False  # its lines do not lie along the innermost axis at all
    points: float = 0.0  # products between the transforms: maps, function, matrix
    each: float = math.inf  # bytes of one image or volume of them
    folds: float = 0.0  # points a fold's kernel takes the time of at the least


#: Voxels below which the one pass of a fold does not fill a card: at 5 x 136 x
#: 156 it is 39 blocks for the 84 processors of an A40 (src/tests/bench_epi.py).
FOLD_FILLS = 6e5


def _log2(n: int) -> float:
    return math.log2(max(n, 2))


def _steps(n: int) -> float:
    """What a line kernel's transform of length ``n`` costs a point, in steps
    of a radix of two (runtime/cuda/lines/transform.h): log2 of its power of
    two, and for each stage of an odd factor m the m multiply-adds and the
    twiddle's four, where a step of two takes about four."""
    odd = n // (n & -n)
    steps = math.log2(n // odd)
    if odd == 1:
        return max(steps, 1.0)
    outer = odd
    if odd > 25:  # MRLANG_LINES_ONCE
        outer = next((a for a in range(3, 32, 2) if odd % a == 0 and odd <= a * a), odd)
    stages = [outer] if outer == odd else [outer, odd // outer]
    return steps + sum((m + 4) / 4 for m in stages)


def _inner(f):
    """The operator under an adjoint, and whether it was one."""
    from ._linop import _Adjoint

    return (f.op, True) if isinstance(f, _Adjoint) else (f, False)


def _bytes(t) -> int:
    return 0 if t is None else t.numel() * t.element_size()


def _weights(op):
    """What a factor reads beside the data.  Maps that are made when they are
    needed (``CoilKernels``) are not made for this: only their shape counts."""
    from ._linop import as_given

    held = as_given(op) if "_spread" in vars(op) else vars(op).get("weights")
    if held is None and hasattr(type(op), "weights"):
        return _MADE_LATER.expand(op.oshape)
    return held


_MADE_LATER = torch.ones((), dtype=torch.complex64)


def _read_beside(op, points: int) -> float:
    """Bytes a pointwise factor reads beside the data: its maps or function,
    once more for every coil that shares them.  What is spread along an axis
    (a map for all frames) is read again there too, unless it is a line."""
    weights = _weights(op)
    if weights is None:
        return 0.0
    places = getattr(op, "places", None)
    channels = max(op.ishape[1], 1) if type(op).__name__ == "Mix" else 1
    if places is not None:
        # An index for every point, and entries for the sampled ones.
        again = points / channels / places.numel()
        return again * (_bytes(places) + _bytes(weights))
    held = weights.numel()
    if type(op).__name__ == "Mix":
        # A triangle packed in the first axis, or a matrix in the first two.
        entries = weights.shape[0]
        if not op.packed and weights.dim() > 1:
            entries *= weights.shape[1]
        wanted = entries * points / channels
    else:
        wanted = points
    if held < wanted / 64 and held * weights.element_size() < 1 << 20:
        return float(_bytes(weights))  # a line or a matrix: it stays cached
    return wanted * weights.element_size()


def _products(g, points: int) -> float:
    """Numbers multiplied: one for a map or a function, one for every
    coefficient a matrix takes into each it gives."""
    if type(g).__name__ == "Mix":
        return float(points * min(g.ishape[g.axis], g.oshape[g.axis]))
    return float(points) if _weights(g) is not None else 0.0


def _chain(op) -> list:
    """The chain in order of application, a tuple for each factor that moves
    data: ``("fft", axes, shape)`` with axes counted from the last, and
    ``("loop", shape in, shape out, bytes beside, whether it only fills or
    crops, products)``, 2 for one that wraps around a shorter axis."""
    out: list = []
    before = None  # the weights read last
    for f in reversed(op._factors()):
        g, _ = _inner(f)
        ins, outs = tuple(f.ishape), tuple(f.oshape)
        name = type(g).__name__
        if name in ("Reshape", "Permute", "Identity"):
            continue
        if name == "FFT":
            before = None
            out.append(("fft", tuple(a - len(ins) for a in g.axes), ins))
        else:
            # ``W^H W``: the second reads what the first has just read.
            points = max(math.prod(ins), math.prod(outs))
            weights = _weights(g)
            beside = 0.0 if weights is before else _read_beside(g, points)
            before = weights
            pad = 0 if name != "Pad" else 2 if g.wrap else 1
            out.append(("loop", ins, outs, beside, pad, _products(g, points)))
    return out


def _loops(chain: list, i: int):
    """The loops from place ``i`` on, up to the next transform."""
    while i < len(chain) and chain[i][0] == "loop":
        yield chain[i]
        i += 1


def plain(op) -> list[Pass]:
    """The passes of the plain kernel, each one call for all there is."""
    chain, found, i = _chain(op), [], 0
    d = _spatial(chain)
    while i < len(chain):
        if chain[i][0] == "fft":
            _, axes, shape = chain[i]
            v = math.prod(shape)
            for a in axes:
                work = v * _log2(shape[a])
                found.append(
                    Pass(
                        2 * COMPLEX * v,
                        work,
                        COMPLEX * v,
                        1,
                        True,
                        -1 not in axes,
                        each=COMPLEX * math.prod(shape[-d:]),
                    )
                )
            i += 1
            continue
        run = list(_loops(chain, i))
        first, last = math.prod(run[0][1]), math.prod(run[-1][2])
        beside = sum(r[3] for r in run)
        found.append(
            Pass(
                COMPLEX * (first + last) + beside,
                0.0,
                COMPLEX * max(first, last) + beside,
                1,
                False,
                points=sum(r[5] for r in run),
            )
        )
        i += len(run)
    return found


def _spatial(chain: list) -> int:
    """How many of the last axes the transforms go over."""
    return -min((a for s in chain if s[0] == "fft" for a in s[1]), default=-1)


def _places(op, chain: list) -> int:
    """The volumes a line kernel takes one after the other: the entries of the
    axes in front of the transforms, but for those a matrix mixes."""
    shape = next(s[2] for s in chain if s[0] == "fft")
    mixed = 1
    for f in op._factors():
        g, _ = _inner(f)
        if type(g).__name__ == "Mix":
            mixed = max(mixed, g.ishape[g.axis], g.oshape[g.axis])
    return max(math.prod(shape[: len(shape) - _spatial(chain)]) // mixed, 1)


#: Pieces of the first axis the inner passes of a volume go in
#: (runtime/cuda/lines/lines.cuh, ``slabs()``).
SLABS = 4


def _folded(op) -> list[Pass] | None:
    """The normal operator of a regular pattern (runtime/cuda/lines/fold.cuh);
    or None.  Where the axes fold one after the other it is one pass: the image
    read and written once, the maps read once, and there and back a short
    transform for every coil.  Where all places fall at once and a transform is
    left, there are three for every few coils: the image and their maps read and
    the sums written, the sums transformed there and back, and the image added
    to."""
    factors = [_inner(f)[0] for f in op._factors()]
    folds = [f for f in factors if type(f).__name__ == "Fold"]
    if len(folds) < 2 or type(factors[0]).__name__ not in ("Coils", "Multiply"):
        return None
    image, held = math.prod(op.ishape), math.prod(factors[0].oshape)
    maps = _read_beside(factors[0], held)
    # After the first fold the data is as short as it gets before a transform.
    ffts = [f for f in factors if type(f).__name__ == "FFT"]
    work = sum(math.prod(f.oshape) * _steps(f.oshape[a]) for f in ffts for a in f.axes)
    points = 2.0 * held
    if len(folds) > 2 or not ffts:
        if len(folds) > 2:  # the phases of the second fold, on the short lines
            points += 2.0 * math.prod(ffts[0].oshape)
        moved = 2 * COMPLEX * image + maps
        least = points * max(1.0, FOLD_FILLS / image)
        return [Pass(moved, work, moved, 1, False, points=points, folds=least)]
    places, coils = folds[0].many, held // image
    some = min(coils, places // 2 if places >= 4 else 1)  # at_a_time in fold.cuh
    times, sums = -(-coils // some), COMPLEX * held // places
    moved = 3 * COMPLEX * image * times + 2 * maps + 4 * sums
    return [Pass(moved, work, moved, 3 * times, False, points=points, folds=points)]


def lines(op) -> list[Pass]:
    """The passes of the generated line kernel, a volume at a time."""
    folded = _folded(op)
    if folded is not None:
        return folded
    chain = _chain(op)
    found: list[list[float]] = []  # points in and out, work, bytes beside, products
    waiting = [0.0, 0.0]  # the last two, for the pass that comes next
    short: dict[int, int] = {}  # axes zero-filled but not transformed yet
    last = None  # the axis of the pass before
    for i, s in enumerate(chain):
        if s[0] == "loop":
            _, ins, outs, beside, pad, products = s
            if pad:
                for a in range(-len(ins), 0):
                    if outs[a] > ins[a] or (pad == 2 and outs[a] < ins[a]):
                        short[a] = ins[a]
            where = found[-1] if found else waiting
            where[-2] += beside
            where[-1] += products
            continue
        _, axes, shape = s
        crop = {}
        for _, ins, outs, _, pad, _ in _loops(chain, i + 1):
            if pad:
                crop.update(
                    {
                        a: outs[a]
                        for a in range(-len(ins), 0)
                        if outs[a] < ins[a] or (pad == 2 and outs[a] > ins[a])
                    }
                )
        done: dict[int, int] = {}

        def points(shape=shape, done=done):
            n = math.prod(shape)
            for a, k in (short | done).items():
                n = n // shape[a] * k
            return n

        order = sorted(axes)
        meet = last in axes  # undone around the factors in between
        if meet:
            order = [last, *(a for a in reversed(order) if a != last)]
        for j, a in enumerate(order):
            into = points()
            short.pop(a, None)
            work = points() * _steps(shape[a])
            if a in crop:
                done[a] = crop[a]
            if j == 0 and meet:
                found[-1][1] = points()
                found[-1][2] += work
            else:
                found.append([into, points(), work, *waiting])
                waiting = [0.0, 0.0]
            last = a
    places = _places(op, chain)
    outer = len(found) - 1 if _spatial(chain) > 2 else 0
    passes = []
    for i, (into, out, work, beside, products) in enumerate(found):
        calls = places * (SLABS if 0 < i < outer else 1)
        flight = (COMPLEX * max(into, out) + beside) / calls
        moved, each = COMPLEX * (into + out) + beside, COMPLEX * max(into, out) / places
        passes.append(
            Pass(moved, work, flight, calls, False, points=products, each=each)
        )
    return passes


#: Points that go through a transform at once where images are many
#: (runtime/cuda/lines/callbacks.cuh, ``MRLANG_LINES_BATCH``).
BATCH = 1 << 22


#: What a card moves for a number read alone: 64 bytes, eight numbers.  A plan
#: over planes jumps from line to line in the image (A40, 192^3, rank 4, 8
#: coils: 211 ms, where the whole transform took 76).
ACROSS = 8


def _batches(op) -> tuple[int, int, int, int, float]:
    """How ``callbacks.cuh`` goes over an operator: the points of an image, the
    images there are, those in a batch, the coefficients a matrix mixes, and
    the part of the spectra kept between the transforms."""
    chain = _chain(op)
    d = _spatial(chain)
    shape = next(s[2] for s in chain if s[0] == "fft")
    volume = math.prod(shape[-d:])
    mixed, kept = 1, 1.0
    for f in op._factors():
        g, _ = _inner(f)
        if type(g).__name__ == "Mix":
            mixed = max(mixed, g.ishape[g.axis])
            if g.places is not None:
                kept = g.weights.shape[1] / g.places.numel()
    items = max(math.prod(op.ishape[:-d]) // mixed, 1)
    runs = -(-items // max(BATCH // volume, 1))
    return volume, items, -(-items // runs), mixed, kept


def callback_volumes(op) -> int:
    """Bytes the callbacks' kernel holds: the volume its transforms work in, as
    much again for cuFFT, and the spectra between them, gathered or whole."""
    volume, _, batch, mixed, kept = _batches(op)
    held = 2.0 if mixed == 1 else 1 + mixed if kept == 1.0 else 2 + mixed * kept
    return int(COMPLEX * volume * batch * held)


def callbacks(op) -> list[Pass]:
    """The passes of the library's transform with everything else inside it
    (runtime/cuda/lines/callbacks.cuh): those of the transform for every coil
    and coefficient, what the maps and the function add to its first read and
    last write, and a matrix's own pass over the samples it is kept at."""
    chain = _chain(op)
    volume, items, batch, mixed, kept = _batches(op)
    alone = op._kept.get("inside", False)  # ``_choices.inside``
    points = max(math.prod(s[2]) for s in chain if s[0] == "fft")
    calls = points // (volume * items) * -(-items // batch)
    each = COMPLEX * volume
    flight = each * batch
    found = []
    for s in chain:
        if s[0] == "fft":
            _, axes, shape = s
            v = math.prod(shape)
            # Along readouts the function does not vary along, the two cancel.
            for a in axes[:-1] if alone else axes:
                work, apart = v * _log2(shape[a]), -1 not in axes
                found.append(
                    Pass(2 * COMPLEX * v, work, flight, calls, True, apart, each=each)
                )
        else:
            _, ins, outs, beside, _, products = s
            v = max(math.prod(ins), math.prod(outs))
            if alone and products <= v:
                # The image and the maps are read across their lines.
                beside = ACROSS * beside + (ACROSS - 1) * COMPLEX * v
            # A matrix reads and writes what the transforms have left there,
            # and those touch the places it is kept at only: they were
            # counted above with whole volumes.
            matrix = products > v
            own = (4 * kept - 2) * COMPLEX * v if matrix else 0.0
            found.append(
                Pass(
                    beside + own,
                    0.0,
                    flight,
                    calls // mixed if matrix else 0,
                    False,
                    points=products * (kept if matrix else 1.0),
                    each=each,
                )
            )
    return found
