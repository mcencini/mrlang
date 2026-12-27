"""The encodings that were timed, rebuilt from what their record says.

``bench/timings.jsonl`` has one timing a line: the machine, the encoding, its
sizes, the way it was run, milliseconds and the peak memory.  Only shapes
matter to the counts (``src/mrlang/_counts.py``), so the maps and functions here
are single numbers spread over their shapes and hold no memory.
"""

import contextlib
import gzip
import json
import math
import pathlib

import torch
from mrlang import _choices, _lattice, _layout
from mrlang._linop import FFT, Coils, Diagonal, Mix, Pad, Sampling, _Compose
from mrlang._rewrite import folded
from patterns import lattice

#: Of the grid, the part with samples in ``bench_encodings.py``'s igrog case:
#: half as many as grid points, thrown at random.
KEPT = 1 - math.exp(-0.5)
HOST = torch.device("cpu")
FILE = pathlib.Path(__file__).resolve().parents[1] / "bench" / "timings.jsonl"
#: Those of processors, thousands of them; ``gzip -c new.jsonl >>`` adds more.
PROCESSORS = FILE.with_name("timings-cpu.jsonl.gz")


def records(path=FILE) -> list[dict]:
    text = pathlib.Path(path).read_bytes()
    if text[:2] == b"\x1f\x8b":
        text = gzip.decompress(text)
    lines = text.decode().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def convolution(
    coils: int, rank: int, small, long, splits=0, storage=torch.float32, array=None
):
    """The product a convolution is (``schedules::convolution`` of
    runtime/common/schedules.h): maps, a ramp for the axes taken by parity,
    zero-filling from ``small`` to ``long``, transform, function, and back.  Its
    arrays are one number spread over their shapes, as it is counted and not run,
    unless ``array(shape, dtype, device)`` gives others."""

    def spread(shape, dtype):
        if array is not None:
            return array(shape, dtype, torch.device("cpu"))
        return torch.ones((), dtype=dtype).expand(tuple(shape))

    lead = (coils, rank) if rank > 1 else (coils,)
    image, big = (*lead, *small), (*lead, *long)
    maps = (coils, *(1 for _ in lead[1:]), *small)
    first = [Coils(spread(maps, torch.complex64), image[1:])]
    if splits:  # half a frequency further along those axes
        ramp = small[-2:] if len(small) > 2 else small[-1:]
        first.append(Diagonal(spread(ramp, torch.complex64), image))
    if big != image:
        first.append(Pad(image, big, corner=True))
    first.append(FFT(big, axes=tuple(range(len(lead), len(big))), centred=False))
    if rank > 1:
        entries = rank * (rank + 1) // 2
        middle = Mix(spread((entries, *long), storage), big, axis=1, packed=True)
    else:
        middle = Diagonal(spread(long, storage), big)
    return _Compose([*(f.H for f in first), middle, *reversed(first)])


#: Whether the arrays of an encoding are there, to run it, and not only counted.
_THERE = False


def _of(shape, dtype=torch.complex64):
    if _THERE:
        return torch.ones(tuple(shape), dtype=dtype)
    return torch.zeros((), dtype=dtype).expand(tuple(shape))


@contextlib.contextmanager
def there():
    """Inside, ``made`` gives operators that can run."""
    global _THERE
    _THERE = True
    try:
        yield
    finally:
        _THERE = False


def _around(first: list, middle: list):
    """``first^H middle first`` for factors in order of application."""
    turned = [f.H for f in first]
    return _Compose([*turned, *reversed(middle), *reversed(first)])


def columned(r: dict) -> bool:
    """Whether a volume with whole readouts goes without the transform along them."""
    return r["variant"] == "lines-columns"


def made(r: dict):
    """The normal operator of a record."""
    case, n, c = r["case"], tuple(r["shape"]), r["coils"]
    rank, frames = r.get("rank", 4), r.get("frames", 20)
    entries, d = rank * (rank + 1) // 2, len(n)
    real, axes = torch.float32, tuple(range(-d, 0))
    small = torch.bfloat16 if r.get("bf16") else torch.float32

    def transform(shape, axes):
        return FFT(shape, axes=tuple(a % len(shape) for a in axes))

    if case == "items":  # flat images side by side, or one of them
        some = 1 if r["variant"].endswith("each") else r["items"]
        rank = r.get("rank", 1)
        full = _choices._filled if _THERE else _choices._spread
        return _choices._items(c, some, rank, n, r.get("traj", False), HOST, full)
    if case == "off-grid":
        # One frequency set at the image's size, or all on a zero-filled grid.
        rank, whole = r.get("rank", 1), r["variant"] == "lines"
        full = _choices._filled if _THERE else _choices._spread
        long, splits = (r["long"], 0) if whole else (n, d)
        return convolution(c, rank, n, tuple(long), splits, real, full)
    if case == "cartesian":
        shape = (c, *n)
        S = Sampling(_of(n, real), shape)
        return _around([Coils(_of(shape), n), transform(shape, axes)], [S, S.H])
    if case == "readouts":
        # Alike along the last axis, whose transform cancels but in the library's.
        shape = (c, *n)
        if not columned(r):
            S = Sampling(_of(n, real), shape)
            return _around([Coils(_of(shape), n), transform(shape, axes)], [S, S.H])
        first = [Coils(_of(shape), n), transform(shape, (-3, -2))]
        return _around(first, [_layout._Lines(_of((*n[:2], 1), real), shape)])
    if case == "regular":  # large EPI, by bench_epi.py: whole transforms or short
        shape = (c, *n)
        S = Sampling(lattice(n, *r["every"], r["pf"])[..., None].float(), shape)
        first = [Coils(_of(shape), n)]
        if r["variant"].endswith("whole"):
            return _around([*first, transform(shape, axes)], [S, S.H])
        C, F = first[0], transform(shape, axes)
        short = [C.H, F.H, _lattice.regular([S.H, S]), F, C]
        return _Compose(_lattice._made(folded(short)))
    if case == "cine":
        shape = (c, frames, *n)
        S = Sampling(_of((frames, *n), real), shape)
        C = Coils(_of((c, 1, *n)), (frames, *n))
        return _around([C, transform(shape, axes)], [S, S.H])
    if case in ("subspace", "igrog"):
        shape = (c, rank, *n)
        if case == "igrog":  # kept at the places that have samples
            points = round(KEPT * math.prod(n))
            places = _of(n, torch.int32)
            M = Mix(
                _of((entries, points), real), shape, axis=1, packed=True, places=places
            )
        else:
            M = Mix(_of((entries, *n), real), shape, axis=1, packed=True)
        first = [Coils(_of((c, 1, *n)), shape[1:]), transform(shape, axes)]
        if columned(r):
            first[1] = transform(shape, (-3, -2))
            M = _layout._LineMix(_of((entries, *n[:2], 1), real), shape)
        return _around(first, [M])
    if case in ("wave", "shuffling"):
        lead = (c,) if case == "wave" else (c, rank)
        big = (*n[:2], 3 * n[2])
        shape = (*lead, *big)
        maps = _of((c, *n)) if case == "wave" else _of((c, 1, *n))
        if case == "wave":
            S = Sampling(_of(big, real), shape)
            middle = [S, S.H]
        else:
            middle = [Mix(_of((entries, *big), real), shape, axis=1, packed=True)]
        first = [
            Coils(maps, (*lead[1:], *n)),
            Pad((*lead, *n), shape),
            transform(shape, (-1,)),
            Diagonal(_of(big), shape),
            transform(shape, (-3, -2)),
        ]
        return _around(first, middle)
    if case in ("stack", "radial", "radial-subspace"):
        # A stack of stars is zero-filled in its plane, others along all axes,
        # but for those of a unit's parity (2^splits units).
        whole = [2] * d if case != "stack" else [2, 2, 1]
        splits = r.get("splits", 0)
        long = tuple(
            k * m if a >= splits else m
            for a, (k, m) in enumerate(zip(whole, n, strict=True))
        )
        rank = rank if case == "radial-subspace" else 1
        return convolution(c, rank, n, long, splits, small)
    raise ValueError(case)
