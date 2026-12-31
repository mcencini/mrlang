"""What a factor says of slabs, against the factor itself.

A product goes slab by slab along its leading axis by what each factor declares
(``_restrict`` of _stream.py).  That slabs then give the whole product is proved in
verification/MriVerification/Slabs.lean from three laws, which are checked here for
the factors of random products: the slab of an output is what the part for that slab
makes of the slab of the input, or of all of it, and where the axis is summed away the
parts add up.  Slabs of any size, uneven ones too, in any order.

``MRLANG_SLABS=a:b`` draws other seeds.
"""

import collections
import os
import random

import pytest
import torch
from mrlang._apply import MissingKernel
from mrlang._stream import _restrict, bare, find_split
from test_composed import drawn
from test_random_encodings import draw, made
from test_random_products import KINDS, Draw

FIRST, LAST = map(int, os.environ.get("MRLANG_SLABS", "0:60").split(":"))


def _take(a: int, b: int):
    def take(w):
        return w[a:b]

    take.rows, take.whole, take.device = take, lambda w: w, None
    return take


def _cuts(r: random.Random, count: int) -> list[tuple[int, int]]:
    inner = r.sample(range(1, count), r.randrange(1, min(count, 4)))
    at = [0, *sorted(inner), count]
    pairs = list(zip(at[:-1], at[1:], strict=True))
    r.shuffle(pairs)
    return pairs


def _like(shape, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def _in_slabs(parts, count, sliced, summed, x, oshape, r) -> torch.Tensor:
    """The loop that the proof is about.  ``parts``: the operators of one slab, the
    first that acts first."""
    out = torch.full(oshape, 0 if summed else complex("nan"), dtype=torch.complex64)
    for a, b in _cuts(r, count):
        y = x[a:b] if sliced else x
        for part in parts:
            f = part(b - a, _take(a, b))
            assert tuple(f.ishape) == tuple(y.shape), f
            y = f(y)
        if summed:
            out += y
        else:
            out[a:b] = y
    return out


def _off(got, want, x) -> float:
    size = max(float(want.abs().max()), 1e-2 * float(x.abs().max()))
    return float((got - want).abs().max()) / size


def laws(factors, seed: int, seen: collections.Counter) -> None:
    r = random.Random(seed)
    for f in factors:
        f = bare(f)
        for present in (False, True):
            if present and not f.ishape or (way := _restrict(f, present)) is None:
                continue
            there, build = way
            count = f.ishape[0] if present else f.oshape[0]
            if present and there:
                assert f.oshape[0] == count, (seed, f)
            if count < 2 or not (present or there):
                continue
            x = _like(f.ishape, seed)
            try:
                got = _in_slabs([build], count, present, not there, x, f.oshape, r)
                want = f(x)
            except MissingKernel:  # one that is only shipped as part of a product
                seen["alone without a kernel"] += 1
                continue
            assert _off(got, want, x) < 3e-5, (seed, present, there, f)
            seen[type(getattr(f, "op", f)).__name__, present, there] += 1


def loops(op, seed: int, seen: collections.Counter) -> None:
    """All of a product: what is ahead of the loop and behind it runs once."""
    if (split := find_split(op)) is None:
        return
    r, x = random.Random(seed), _like(op.ishape, seed)
    y = x
    for f in split.pre:
        y = f(y)
    shape = split.core[-1].oshape
    y = _in_slabs(split.builders, split.count, split.sliced, split.summed, y, shape, r)
    for f in split.post:
        y = f(y)
    want = x
    for f in reversed(op._factors()):
        want = bare(f)(want) if f is op else f(want)
    assert _off(y, want, x) < 5e-5, (seed, op)
    seen["loop", split.sliced, split.summed] += 1


def products(seed: int):
    from mrlang._linop import _Compose

    kind = random.Random(seed).choice(["small", *KINDS])
    factors = drawn(seed, 12) if kind == "small" else KINDS[kind](Draw(seed))
    if factors and max(torch.Size(f.oshape).numel() for f in factors) < 300_000:
        yield _Compose(list(reversed(factors)), simple=True)


def encodings(seed: int):
    at, arrays = draw(seed)
    A = made(at, arrays)
    yield from (A, A.H, A.N)


@pytest.mark.parametrize("make", [products, encodings])
def test_slabs_keep_the_laws(make):
    seen = collections.Counter()
    for seed in range(FIRST, LAST):
        for op in make(seed):
            laws(op._factors(), seed, seen)
            try:
                loops(op, seed, seen)
            except MissingKernel:
                seen["loop without a kernel"] += 1
    print(dict(seen))
    loop = sum(n for k, n in seen.items() if k[0] == "loop")
    assert loop > (LAST - FIRST) // 10 and len(seen) > 10
