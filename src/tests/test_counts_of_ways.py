"""What a way says that it moves and holds, against what its launches touch and hold.

The score of the ways (runtime/common/score.h) reads these numbers, so a wrong one is a
wrong choice.  The card's kernels run on a processor, where count.cpp sees each load and
store: of every launch the memory that it touches, each number once.  A card moves more
where numbers lie apart, 32 bytes for each, which neither of the two has.
``MRLANG_WAYS=a:b`` draws other products."""

import ctypes
import math
import sys

import card_on_host
import pytest
import torch
from mrlang import _composed
from mrlang._coils import CoilKernels as Kernels
from mrlang._coils import Made
from mrlang._linop import _Compose
from mrlang._sampled import Sampled
from test_every_way import ASKED, CARD, FAMILIES, FIRST, LAST, Draw

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or card_on_host.COUNTING is None,
    reason="clang counts, and a block's threads take turns on Linux only",
)
MOST, NAMED = 60_000, 32
#: Products that were counted wrong once: weights between two matrices, a matrix that
#: is there at the sampled places only, one number of a map beside the map, weights that
#: are turned with their planes for each item, planes of several images made of one.
ONCE_WRONG = {
    "crowd": (1008, 1013, 4014),
    "around": (1013, 1016),
    "readout": (1, 7),
    "volumes": (12, 25),
}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    how = {"define": ("MRLANG_CUBE_LEAST=1",), "counted": True}
    lib = card_on_host.lines(tmp_path_factory.mktemp("counts"), unit, **how)
    lib.count_touched.restype = lib.mrlang_lines_held_bytes.restype = ctypes.c_uint64
    lib.card_is(84)  # processors enough for planes in one launch
    return lib


def _tensors(held) -> list[torch.Tensor]:
    """The tensors that a way keeps, and those of what it keeps."""
    found = []
    for h in held:
        some = [h] if torch.is_tensor(h) else getattr(h, "__dict__", {}).values()
        found += [t for t in some if torch.is_tensor(t)]
    return found


def _matrices(factors: list) -> set[int]:
    """Where those lie that turn a coil's k-space kernel into its map: a few KiB for all
    coils, tables of a transform like its own."""
    kernels = [f for f in (getattr(f, "op", f) for f in factors) if type(f) is Kernels]
    return {m.data_ptr() for f in kernels for m in Made(f).by}


def _unseen(factors: list) -> int:
    """Bytes that a count may say and ``count.cpp`` does not see: a place that several
    samples have in common is taken for each of them, and a frame of padding alone
    leaves its numbers of the basis where they are."""
    found = 0
    for S in (getattr(f, "op", f) for f in factors):
        if type(S) is Sampled:
            real = (S.positions >= 0).all(-1)
            at = S.positions[real]
            each = 8 * math.prod(S.ishape[: len(S.ishape) - at.shape[1]])
            found += each * (len(at) - len(torch.unique(at, dim=0)))
            found += each * int((~real.reshape(-1, real.shape[-1]).any(1)).sum())
    return found


def _slab(lib, work: int, arrays: range) -> list[int]:
    """Where planes are brought together: right before what they keep in the cache, 128
    bytes a plane more than the two hold as work."""
    more = [lib.count_bytes(a) + lib.count_bytes(a + 1) - work for a in arrays[:-1]]
    found = [
        a
        for a, m in zip(arrays, more, strict=False)
        if 0 < m <= 128 * 84 and m % 128 == 0
    ]
    assert len(found) == 1, more
    return found


def touched(lib, way, x, y, turned=False, tables=frozenset()) -> tuple[int | None, int]:
    """Bytes that the launches of a way touch, without the transforms' own ``tables``,
    and those of the working memory.  What planes keep in the cache is not counted."""
    lib.mrlang_lines_release()  # else it is not seen how much is allocated
    lib.count_forget()
    known = {}
    for t in [x, y, *_tensors(way._held)]:
        s = t.untyped_storage()
        known.setdefault(s.data_ptr(), s.nbytes())
    skipped = set()
    for at, size in known.items():
        array = lib.count_array(ctypes.c_void_p(at), ctypes.c_size_t(size))
        assert array >= 0
        skipped |= {array} if at in tables else set()
    way._apply_native(x, y)
    launches = min(lib.card_ran((ctypes.c_int * 3)()), 4095) + 1
    arrays = range(lib.count_arrays())
    assert len(arrays) < NAMED
    work = 0 if any(p.meanwhile for p in way.counted()) else way.work * 8
    mine = [a for a in arrays if a < len(known) or lib.count_bytes(a) == work > 0]
    if turned:
        mine += _slab(lib, way.work * 8, arrays[len(known) :])
    if len(mine) > len(known) + 1:  # a table of a transform is as large as the work
        return None, 0
    mine = [a for a in mine if a not in skipped]
    sides = [(k, a, w) for k in range(launches) for a in mine for w in (0, 1)]
    return sum(lib.count_touched(*s) for s in sides), lib.mrlang_lines_held_bytes()


@pytest.mark.parametrize("kind", ASKED or list(FAMILIES))
def test_a_way_moves_and_holds_what_it_says(kind, library, monkeypatch):
    monkeypatch.setattr(_composed, "_library", lambda d: _composed._entries(library))
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)
    host = torch.device("cpu")
    for seed in (*range(FIRST, LAST, 5), *ONCE_WRONG.get(kind, ())):
        factors = FAMILIES[kind](Draw(seed))
        if not factors or max(math.prod(f.oshape) for f in factors) > MOST:
            continue
        op = _Compose(list(reversed(factors)), simple=True)
        x = torch.randn(op.ishape, dtype=torch.complex64)
        for name, way in _composed.ways(op, host, lacking=False).items():
            passes = None if isinstance(way, str) else way.counted()
            if not passes or len(_tensors(way._held)) > NAMED - 8:
                continue
            kind_of_way = name.split(" / ")[-1].split()[0]
            assert kind_of_way in CARD
            y = torch.empty(op.oshape, dtype=torch.complex64)
            how = {"turned": kind_of_way == "turned", "tables": _matrices(factors)}
            seen, held = touched(library, way, x, y, **how)
            if seen is None:
                continue
            said = sum(p.moved for p in passes)
            off = max(seen - said, said - _unseen(factors) - seen)
            assert off < 0.01 * seen, (seed, name, said, seen)
            # Beside the work there are only tables of the transforms and of the planes.
            work = way.work * 8
            assert work <= held < 1.05 * work + 32_768, (seed, name, work, held)
