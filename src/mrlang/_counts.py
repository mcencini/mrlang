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

COMPLEX = 8


@dataclass(frozen=True)
class Pass:
    moved: float  # bytes read and written
    work: float  # points x log2(length) of transforms
    flight: float  # bytes of the volumes one call works on
    calls: int  # launches
    library: bool  # the transform is the library's
    apart: bool = False  # its lines do not lie along the innermost axis at all


def _log2(n: int) -> float:
    return math.log2(max(n, 2))


def _inner(f):
    """The operator under an adjoint, and whether it was one."""
    from ._linop import _Adjoint

    return (f.op, True) if isinstance(f, _Adjoint) else (f, False)


def _bytes(t) -> int:
    return 0 if t is None else t.numel() * t.element_size()


def _read_beside(op, points: int) -> float:
    """Bytes a pointwise factor reads beside the data: its maps or function,
    once more for every coil that shares them.  What is spread along an axis
    (a map for all frames) is read again there too, unless it is a line."""
    weights = getattr(op, "weights", None)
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
        entries = weights.shape[0] * (weights.shape[1] if weights.dim() == 3 else 1)
        wanted = entries * points / channels
    else:
        wanted = points
    if held < wanted / 64 and held * weights.element_size() < 1 << 20:
        return float(_bytes(weights))  # a line or a matrix: it stays cached
    return wanted * weights.element_size()


def _chain(op) -> list:
    """The chain in order of application, a tuple for each factor that moves
    data: ``("fft", axes, shape)`` with axes counted from the last, and
    ``("loop", shape in, shape out, bytes beside, cropped axes)``."""
    out: list = []
    before = None
    for f in reversed(op._factors()):
        g, _ = _inner(f)
        ins, outs = tuple(f.ishape), tuple(f.oshape)
        name = type(g).__name__
        if name in ("Reshape", "Permute", "Identity"):
            continue
        if name == "FFT":
            out.append(("fft", tuple(a - len(ins) for a in g.axes), ins))
        else:
            # ``W^H W``: the second reads what the first has just read.
            points = max(math.prod(ins), math.prod(outs))
            beside = 0.0 if before is g else _read_beside(g, points)
            out.append(("loop", ins, outs, beside, name == "Pad"))
        before = g
    return out


def _loops(chain: list, i: int):
    """The loops from place ``i`` on, up to the next transform."""
    while i < len(chain) and chain[i][0] == "loop":
        yield chain[i]
        i += 1


def plain(op, coils: int = 1, together: int = 1) -> list[Pass]:
    """The passes of the plain kernel, ``together`` coils in a call."""
    calls = math.ceil(coils / max(together, 1))
    chain, found, i = _chain(op), [], 0
    while i < len(chain):
        if chain[i][0] == "fft":
            _, axes, shape = chain[i]
            v = math.prod(shape)
            for a in axes:
                work = v * _log2(shape[a])
                held = COMPLEX * v / calls
                found.append(
                    Pass(2 * COMPLEX * v, work, held, calls, True, -1 not in axes)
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
                (COMPLEX * max(first, last) + beside) / calls,
                calls,
                False,
            )
        )
        i += len(run)
    return found


def lines(op, coils: int = 1, together: int = 1) -> list[Pass]:
    """The passes of the generated line kernel."""
    calls = math.ceil(coils / max(together, 1))
    chain = _chain(op)
    found: list[list[float]] = []  # points in, points out, work, bytes beside
    waiting = 0.0  # bytes beside, for the pass that comes next
    short: dict[int, int] = {}  # axes zero-filled but not transformed yet
    last = None  # the axis of the pass before
    for i, s in enumerate(chain):
        if s[0] == "loop":
            _, ins, outs, beside, pad = s
            if pad:
                for a in range(-len(ins), 0):
                    if outs[a] > ins[a]:
                        short[a] = ins[a]
            if found:
                found[-1][3] += beside
            else:
                waiting += beside
            continue
        _, axes, shape = s
        crop = {}
        for _, ins, outs, _, pad in _loops(chain, i + 1):
            if pad:
                crop.update(
                    {a: outs[a] for a in range(-len(ins), 0) if outs[a] < ins[a]}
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
            work = points() * _log2(shape[a])
            if a in crop:
                done[a] = crop[a]
            if j == 0 and meet:
                found[-1][1] = points()
                found[-1][2] += work
            else:
                found.append([into, points(), work, waiting])
                waiting = 0.0
            last = a
    return [
        Pass(
            COMPLEX * (into + out) + beside,
            work,
            (COMPLEX * max(into, out) + beside) / calls,
            calls,
            False,
        )
        for into, out, work, beside in found
    ]
