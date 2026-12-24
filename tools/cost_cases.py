"""The encodings that were timed, rebuilt from what their record says.

``bench/timings.jsonl`` has one timing a line: the machine, the encoding, its
sizes, the way it was run, milliseconds and the peak memory.  Only shapes
matter to the counts (``src/mrlang/_counts.py``), so the maps and functions here
are single numbers spread over their shapes and hold no memory.
"""

import json
import pathlib

import torch
from mrlang._linop import FFT, Coils, Diagonal, Mix, Pad, Sampling, _Compose

FILE = pathlib.Path(__file__).resolve().parents[1] / "bench" / "timings.jsonl"


def records(path=FILE) -> list[dict]:
    lines = pathlib.Path(path).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _of(shape, dtype=torch.complex64):
    return torch.zeros((), dtype=dtype).expand(tuple(shape))


def _around(first: list, middle: list):
    """``first^H middle first`` for factors in order of application."""
    turned = [f.H for f in first]
    return _Compose([*turned, *reversed(middle), *reversed(first)])


def made(r: dict):
    """The normal operator of a record."""
    case, n, c = r["case"], tuple(r["shape"]), r["coils"]
    rank, frames = r.get("rank", 4), r.get("frames", 20)
    entries, d = rank * (rank + 1) // 2, len(n)
    real, axes = torch.float32, tuple(range(-d, 0))
    small = torch.bfloat16 if r.get("bf16") else torch.float32

    def transform(shape, axes):
        return FFT(shape, axes=tuple(a % len(shape) for a in axes))

    if case == "cartesian":
        shape = (c, *n)
        S = Sampling(_of(n, real), shape)
        return _around([Coils(_of(shape), n), transform(shape, axes)], [S, S.H])
    if case == "cine":
        shape = (c, frames, *n)
        S = Sampling(_of((frames, *n), real), shape)
        C = Coils(_of((c, 1, *n)), (frames, *n))
        return _around([C, transform(shape, axes)], [S, S.H])
    if case in ("subspace", "igrog"):
        shape = (c, rank, *n)
        M = Mix(_of((entries, *n), real), shape, axis=1, packed=True)
        return _around([Coils(_of((c, 1, *n)), shape[1:]), transform(shape, axes)], [M])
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
        lead = (c,) if case != "radial-subspace" else (c, rank)
        # A stack of stars is zero-filled in its plane, others along all axes.
        whole = [2] * d if case != "stack" else [2, 2, 1]
        for a in range(r.get("splits", 0)):
            whole[a] = 1  # a unit of the function at a time, 2^splits of them
        big = tuple(k * m for k, m in zip(whole, n, strict=True))
        shape = (*lead, *big)
        maps = _of((c, *n)) if len(lead) == 1 else _of((c, 1, *n))
        if len(lead) == 1:
            M = Diagonal(_of(big, small), shape)
        else:
            M = Mix(_of((entries, *big), small), shape, axis=1, packed=True)
        first = [
            Coils(maps, (*lead[1:], *n)),
            Pad((*lead, *n), shape, corner=True),
            transform(shape, axes),
        ]
        if r.get("splits"):  # half a frequency further along the split axes
            first.insert(
                2, Diagonal(_of((n[-2], n[-1]) if d > 2 else n[-1:]), first[1].ishape)
            )
            first[1], first[2] = first[2], first[1]
        return _around(first, [M])
    raise ValueError(case)
