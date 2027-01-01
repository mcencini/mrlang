"""Every way that ``_composed.ways`` lists for a product, taken by its name, against
the factors written out (issue 412).  What picks a way by its time may take any, also
those that the rules never take: so each has to give the image, for products of every
kind, written anew and added, with images that begin or end at a page nobody may touch.

A few products run here.  After a change of the planner, of a kernel or of a way through
the passes take fresh ones, for some kinds only or for all::

    export MRLANG_WAYS=20000:21000 MRLANG_FAMILIES=folded,planes
    pytest src/tests/test_every_way.py

``MRLANG_CORE_CACHE=16`` (KiB) cuts strips and slabs from small products, and
``MRLANG_NAMES=slabs,folds`` looks at those ways alone.  How often each ran is printed
(``-s``), and one that never did is an error: nothing was said about it."""

import collections
import math
import os
import random
import sys

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _composed, _native, _runtime
from mrlang._lattice import Fold
from mrlang._linop import FFT, Multiply, _Compose
from mrlang._sampled import Sampled
from test_composed import (
    REFUSED,
    _alike_along,
    _along_the_readout,
    _coils_that_fold,
    _planes,
    _rounds,
    _shot_of_a_slab,
    applied,
    drawn,
)
from test_maps_where_used import NOT_MADE, from_kernels
from test_random_products import KINDS, Draw, _at_an_edge

FIRST, LAST = map(int, os.environ.get("MRLANG_WAYS", "0:10").split(":"))
NAMES = [n for n in os.environ.get("MRLANG_NAMES", "").split(",") if n]
PROCESSOR = {"strips", "thin", "coils", "slabs", "folds", "parts", "passes", "places"}
CARD = {"planes", "turned", "launches", "images"}

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")


def volumes(d: Draw) -> list:
    """Coils of a volume or a plane, there and back, that a thread can hold."""
    r = d.r
    grid = d.some(*[(4, 6, 8, 16, 20)] * r.choice([1, 2, 3]))
    image = (*r.choice([(), (), (2,), (3,)]), *grid)
    shape = (r.choice([1, 2, 4, 5, 8]), *image)
    axes = range(len(shape) - len(grid), len(shape))
    F = d.transform(shape, axes, r.random() < 0.5)
    A = [mr.Coils(d.cplx(*shape), image), *d.weights(shape, 5, 1), *F]
    back = [f.H for f in reversed(A)]
    return [*A, *d.weights(shape, 1, 4, 1), *back][: None if r.random() < 0.8 else -1]


def lattice(d: Draw) -> list:
    """Coils that fold along the first axis, another one there and back, and back."""
    r = d.r
    short, more = r.choice([4, 6, 8, 12]), r.choice([1, 2, 3, 4])
    row, coils = r.choice([4, 8, 16, 24, 64]), r.choice([1, 2, 3, 4, 6, 8])
    grid = (short * more, row, r.choice([1, 2, 5, 8]))[: r.choice([2, 3])]
    onto = torch.arange(short * more) + r.randrange(short * more)
    shape = (coils, *grid)
    small = (coils, short, *grid[1:])
    fold = Fold((onto % short)[:, None], d.cplx(short * more), (short,), shape, 1)
    axis = r.choice([1, 1, 2])
    A = [mr.Coils(d.cplx(*shape), grid), fold, *d.transform(small, [axis], False)]
    middle = d.weights(small, 1, 4, 1)
    return [*A, *middle, *[f.H for f in reversed(A)]]


def kernels(d: Draw) -> list:
    """Coil maps that the passes make from k-space kernels where they use them."""
    seed = d.r.randrange(1 << 40)
    if d.r.random() < 0.6:
        return from_kernels(_coils_that_fold(seed, 24), seed, 3)[0]
    axes = random.Random(seed).choice([1, 2, 2, 3, 3])  # as ``drawn`` begins
    factors, coils = from_kernels(drawn(seed, 24), seed, axes)
    return factors if coils else []


def expanded(d: Draw) -> list:
    """``volumes`` with such maps: beside a transform, where a card makes them too."""
    factors, seed = volumes(d), d.r.randrange(1 << 40)
    for axes in (3, 2, 1):
        made, coils = from_kernels(factors, seed, axes)
        if coils:
            return made
    return []


def uneven(d: Draw) -> list:
    """Sums of transforms, their weights in one array but not evenly apart: groups that
    look alike and are not one launch."""
    r = d.r
    sums, each = r.choice([2, 3, 4]), r.choice([2, 3])
    one = (1, r.choice([4, 6, 8]), r.choice([4, 8, 12]))
    at = [k * r.choice([1, 1, 2]) + r.choice([0, 0, 0, 1]) for k in range(sums * each)]
    W = d.cplx(max(at) + 1, *one[1:])
    F = FFT(one, (1,), centred=False)
    terms = [Multiply(W[k : k + 1], one) @ F for k in at]
    rows = [mr.hstack(terms[k : k + each]) for k in range(0, len(terms), each)]
    B = mr.block_diag(rows)
    back = [FFT(B.oshape, (len(B.oshape) - 1,), centred=False)]
    return [B, *back[: r.randrange(2)]]


def bases(d: Draw) -> list:
    """Images of coefficients to samples of many frames, or back: a matrix at one end,
    planes of several images one way, and coils that add to one image."""
    r = d.r
    grid = d.some((4, 6, 8, 16, 20), (8, 16, 20, 70))
    few, many = r.choice([1, 2, 3, 5]), r.choice([2, 7, 8, 9, 20])
    coils, planes = r.choice([1, 2, 3, 5]), r.choice([(), (), (1,), (3,)])
    image = (few, *planes, *grid)
    shape = (coils, *image)
    axes = (len(shape) - 2, len(shape) - 1)
    maps = mr.Coils(d.cplx(coils, 1, *planes, *grid), image)
    frames = (coils, many, *planes, *grid)
    ahead = [*d.weights(shape, 5, 1), *d.transform(shape, axes, r.random() < 0.5)]
    A = [maps, *ahead, d.matrix(many, shape, 1), *d.weights(frames, 1, 2, 1)]
    return A if r.random() < 0.3 else [f.H for f in reversed(A)]


def padded(d: Draw) -> list:
    """Samples of a few coefficients each, some of them padding, of several coils: a
    launch may end the samples of one coil and begin those of the next."""
    r = d.r
    grid, few = d.some((4, 6, 8), (6, 8, 12)), r.choice([2, 3, 3, 5])
    coils, frames, shots = (
        r.choice([2, 3, 4, 6]),
        r.choice([2, 5, 16]),
        r.choice([3, 24]),
    )
    at = [torch.randint(n, (frames, shots), generator=d.g) for n in grid]
    at = torch.stack(at, -1)
    at[torch.rand(frames, shots, generator=d.g) < 0.3] = -1
    weights = d.cplx(frames, shots) if r.random() < 0.5 else None
    S = Sampled(at, (coils, few, *grid), 2, weights, d.cplx(few, frames))
    F = d.transform(S.ishape, (2, 3), False) if r.random() < 0.3 else []
    A = [*F, S]
    return A if r.random() < 0.7 else [f.H for f in reversed(A)]


FAMILIES = {
    "small": lambda d: drawn(d.r.randrange(1 << 40), 24, odd=d.r.random() < 0.3),
    "folds": lambda d: _coils_that_fold(d.r.randrange(1 << 40), 24),
    "alike": lambda d: _alike_along(d.r.randrange(1 << 40), 24),
    "rounds": lambda d: _rounds(d.r.randrange(1 << 40)),
    "flat": lambda d: _planes(d.r.randrange(1 << 40), 12)[0],
    "readout": lambda d: _along_the_readout(d.r.randrange(1 << 40))[0],
    "volumes": volumes,
    "shots": lambda d: _shot_of_a_slab(d.r.randrange(1 << 40), 12),
    "lattice": lattice,
    "uneven": uneven,
    "bases": bases,
    "padded": padded,
    **KINDS,
    "kernels": kernels,
    "expanded": expanded,
}
ASKED = [f for f in os.environ.get("MRLANG_FAMILIES", "").split(",") if f]


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    """With more of them these small products give no slabs."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 4))
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module", params=["processor", "card"])
def library(request, tmp_path_factory):
    out = tmp_path_factory.mktemp("ways")
    if request.param == "processor":
        lib, every, share = card_on_host.for_processor(out, "any"), PROCESSOR, 1
    else:
        if sys.platform != "linux":
            pytest.skip("a block's threads take turns on Linux only")
        unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
        how = {"define": ("MRLANG_CUBE_LEAST=1",), "guarded": True}
        lib, every, share = card_on_host.lines(out, unit, **how), CARD, 5
    ran = collections.Counter()
    yield lib, share, ran
    print("\nran:", dict(ran))
    if not ASKED and not NAMES and ran:
        assert set(ran) - {"apart"} == every, ran
        assert bool(ran["apart"]) == (every is CARD), ran


def _apart(shape) -> torch.Tensor:
    """Images among others that nobody may touch or read."""
    n = shape[1]
    wide = torch.full((shape[0], n + 3, *shape[2:]), complex("nan+nanj"))
    return wide.to(torch.complex64).narrow(1, 1, n)


def checked(seed: int, factors: list, lib, ran: collections.Counter) -> str | None:
    """Every way through the product, or why it has none."""
    op, host = _Compose(list(reversed(factors)), simple=True), torch.device("cpu")
    listed = _composed.ways(op, host, lacking=False)
    made = {n: w for n, w in listed.items() if not isinstance(w, str)}
    if not made:
        why = _composed.composed(op, host)
        assert isinstance(why, str), (seed, "runs, but no way is listed", op)
        return why
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
    x = _at_an_edge(x, r.random() < 0.4)
    kept = x.clone()
    want, single = x.to(torch.complex128), x
    for f in reversed(op._factors()):
        want = applied(f, want)
        single = applied(f, single).to(torch.complex64)
    # What cancels in exact numbers leaves the rounding of what went in.
    rounding = 1e6 * float((single - want).abs().max())
    size = max(rounding, float(want.abs().max()), 0.1 * float(x.abs().max()))
    there = torch.randn(op.oshape, dtype=torch.complex64, generator=g) * size
    nothing = torch.full(op.oshape, complex("nan+nanj"), dtype=torch.complex64)
    for name in made:
        way = name.split(" / ")[-1].split()[0]  # launches 4: of four coils
        if NAMES and way not in NAMES:
            continue
        # Made from its name, as what picks a way makes it.
        taken = _composed.composed(op, host, name)
        assert not isinstance(taken, str), (seed, name, taken)
        for add in (False, True):
            out = _at_an_edge(there if add else nothing, r.random() < 0.4)
            got = taken._apply_native(x, out, add=add)
            off = (got - want - (there if add else 0)).abs().max() / size
            assert off < 3e-5, (seed, name, "added" if add else "anew", float(off), op)
            assert torch.equal(x, kept), (seed, name, "wrote over its input")
        if min(x.dim(), want.dim()) > 2:  # the images lie apart, as a shot's lines do
            there_, onto = _apart(op.ishape), _apart(op.oshape)
            if taken.runs_apart(there_.copy_(x), onto):
                off = (onto - want).abs().max() / size
                assert off < 3e-5, (seed, name, "apart", float(off), op)
                ran["apart"] += 1
        ran[way] += 1
    return None


@pytest.mark.parametrize("kind", ASKED or list(FAMILIES))
def test_every_way_gives_the_image(kind, library, monkeypatch):
    lib, share, ran = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)  # kernels stay kernels
    good, tried = 0, 0
    for seed in range(FIRST, LAST, share):
        factors = FAMILIES[kind](Draw(seed))
        if not factors or max(math.prod(f.oshape) for f in factors) > 400_000 // share:
            continue
        tried += 1
        refused = checked(seed, factors, lib, ran)
        assert refused is None or refused in (*REFUSED, NOT_MADE), (seed, refused)
        good += refused is None
    if kind != "kernels" or ran.keys() & PROCESSOR:
        assert good >= tried // 3, (good, tried)


@pytest.mark.parametrize("kind", ASKED or list(FAMILIES))
def test_a_solvers_loop_runs_every_way(kind, library, monkeypatch):
    """``A.H @ A`` in the loop of CG in C++, which starts it itself and takes sums from
    its last store, against CG in double precision.  Few iterations: later ones have
    the rounding of the first many times over, however the product is done."""
    if _runtime.solver_library("cpu") is None:
        pytest.skip("the solvers are not built")
    lib, _, _ = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    monkeypatch.setattr(_runtime, "line_libraries", lambda: (lib,))
    # What asks a processor's kernels has to ask this library, not the shipped one.
    monkeypatch.setattr(_native, "host_settings", lambda: lib.mrlang_lines_tune)
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)
    host = torch.device("cpu")
    for seed in range(FIRST, LAST, 5):
        r, factors = random.Random(seed), FAMILIES[kind](Draw(seed))
        if not factors or max(math.prod(f.oshape) for f in factors) > 60_000:
            continue
        there = _Compose(list(reversed(factors)), simple=True)._factors()
        N = _Compose([f.H for f in reversed(there)] + there, simple=True)
        ways = list(_composed.ways(N, host, lacking=False))
        g = torch.Generator().manual_seed(seed)
        b = torch.randn(N.ishape, dtype=torch.complex64, generator=g)
        kept, p = b.clone(), b.to(torch.complex128)

        def exact(v, N=N):
            for f in reversed(N._factors()):
                v = applied(f, v)
            return v

        for _ in range(8):
            p = exact(p / p.norm().clamp(min=1e-30))
        lam = 0.1 * float(p.norm()) or 1.0
        want = torch.zeros_like(p)
        left = p = b.to(torch.complex128)
        for _ in range(iters := r.randint(1, 4)):
            q, size = exact(p) + lam * p, left.norm() ** 2
            step = size / torch.vdot(p.flatten(), q.flatten()).real
            want, left = want + step * p, left - step * q
            p = left + left.norm() ** 2 / size * p
        for name in r.sample(ways, min(3, len(ways))):
            made = _composed.composed(N, host, name)
            got = mr.cg(made, b, lam=lam, iters=iters, tol=0.0)
            off = float((got - want).norm() / want.norm())
            assert off < 1e-4, (seed, name, iters, off, N)
            assert torch.equal(b, kept)
