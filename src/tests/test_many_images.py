"""Flat images of many slices, coils and coefficients through a pass in one launch
(MRLANG_LINES_MANY in runtime/cuda/lines/lines.cuh), on the CPU."""

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _layout
from mrlang._apply import _memref
from mrlang._linop import Pad, resolved
from test_frontend import _against_the_plain_way, _host_line_kernel, ctypes_int

ITEMS, COILS, SMALL, BIG = 5, 3, (12, 10), (24, 20)


def complexes(*shape, generator):
    return torch.randn(*shape, dtype=torch.complex64, generator=generator)


def made_of(kind, storage=None):
    """Normal operators of flat images, and an image."""
    g = torch.Generator().manual_seed(3)
    rank = 3 if "basis" in kind else 1
    pairs = storage is not None
    if kind == "slices, basis":  # every slice of a stack with maps of its own
        image = (ITEMS, rank, *SMALL)
        maps = complexes(COILS, ITEMS, 1, *SMALL, generator=g)
        maps = torch.view_as_real(maps).to(storage) if pairs else maps
        C = _layout._Placed(maps, image, pairs)
    elif kind == "slices":
        image = (ITEMS, *SMALL)
        maps = complexes(COILS, *image, generator=g)
        maps = torch.view_as_real(maps).to(storage) if pairs else maps
        C = _layout._Placed(maps, image, pairs)
    elif kind.startswith("frames"):  # the maps shared, a pattern for each
        image = (ITEMS, *SMALL)
        C = mr.Coils(complexes(COILS, *SMALL, generator=g), image, storage=storage)
    else:  # "basis": one slice
        image = (rank, *SMALL)
        C = mr.Coils(complexes(COILS, 1, *SMALL, generator=g), image, storage=storage)
    wide = (COILS, *image[:-2], *BIG)
    F = mr.FFT(wide, axes=(len(wide) - 2, len(wide) - 1), centred=False)
    Z = Pad((COILS, *image), wide, corner=True)
    if rank > 1:
        T = torch.rand(rank * (rank + 1) // 2, *BIG, generator=g)
        K = mr.Mix(T, wide, axis=len(wide) - 3, storage=storage, packed=True)
    else:
        shape = (ITEMS, *BIG) if kind.startswith("frames") else BIG
        K = mr.Diagonal(torch.rand(shape, generator=g), wide, storage=storage)
    N = Z.H @ F.H @ K @ F @ Z
    if kind == "frames of coils":  # no maps: the coils' own images go in and come out
        return N, complexes(COILS, *image, generator=g)
    return C.H @ N @ C, complexes(*image, generator=g)


KINDS = ["slices, basis", "slices", "frames", "frames of coils", "basis"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("held", [1, 1100, 3000, 1 << 22])
def test_the_answer_is_that_of_one_after_the_other(kind, storage, held, tmp_path):
    """One image to a launch, some of the slices, some of the coils, all."""
    op, x = made_of(kind, storage)
    made = _host_line_kernel(op, tmp_path, define=[f"MRLANG_LINES_TOGETHER={held}"])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    blocks = 500 if held > 3000 else 1 << 20  # one of a small launch has the sum
    _against_the_plain_way(op, made, x, None, ends=True, blocks=blocks)


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.parametrize("kind", KINDS)
def test_a_product_is_a_few_launches(kind, tmp_path, monkeypatch):
    """With a block's threads as threads: one launch a pass, the last one too, in
    which a block adds up the coils one after the other."""
    monkeypatch.setenv("MRLANG_PLANES", "0")  # those of test_plane_in_cache.py
    op, x = made_of(kind)
    if _host_line_kernel(op, tmp_path) is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    (unit,) = tmp_path.glob("*.cu")
    lib = card_on_host.lines(tmp_path, unit)
    made = _host_line_kernel(op, tmp_path)
    fn = getattr(lib, made[0].__name__)
    args = []
    for w in map(resolved, made[1]):
        args += _memref(w) if torch.is_tensor(w) else [ctypes_int(w)]
    y = torch.empty_like(x)
    before = lib.card_ran((card_on_host.ctypes.c_int * 3)())
    assert fn(*_memref(x), *args, *_memref(y)) == 0
    after = lib.card_ran((card_on_host.ctypes.c_int * 3)())
    assert after - before == 3
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5
