"""Slices kept in the card's cache (runtime/cuda/lines/plane.cuh), on the CPU: every
block of the launch at once, a thread of the card a thread here."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._apply import _memref
from mrlang._linop import resolved
from mrlang._native import Ends
from test_frontend import _host_line_kernel, ctypes_int
from test_many_images import complexes, made_of

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")


def at_its_own_size(slices, coils, *plane):
    """Cartesian lines: a pattern for all slices, centred transforms."""
    g = torch.Generator().manual_seed(5)
    maps = complexes(coils, slices, *plane, generator=g)
    mask = torch.rand(*plane, generator=g) < 0.4
    wide = (coils, slices, *plane)
    C = mr.Coils(maps, (slices, *plane))
    F = mr.FFT(wide, axes=(2, 3))
    K = mr.Diagonal(mask.float(), wide)
    return C.H @ F.H @ K @ F @ C, complexes(slices, *plane, generator=g)


def ran(op, x, tmp_path, ends=None):
    """The product by the generated kernel, and how many launches of all blocks."""
    if _host_line_kernel(op, tmp_path) is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    (unit,) = tmp_path.glob("*.cu")
    lib = card_on_host.lines(tmp_path, unit)
    made = _host_line_kernel(op, tmp_path)
    args = []
    for w in map(resolved, made[1]):
        args += _memref(w) if torch.is_tensor(w) else [ctypes_int(w)]
    y = torch.ones_like(x)
    if ends is not None:
        lib.mrlang_lines_ends(ctypes.byref(ends))
    before = lib.card_ran_together()
    assert getattr(lib, made[0].__name__)(*_memref(x), *args, *_memref(y)) == 0
    return y, lib.card_ran_together() - before


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("kind", ["slices", "frames"])
def test_zero_filled_slices(kind, storage, tmp_path):
    op, x = made_of(kind, storage)
    y, together = ran(op, x, tmp_path)
    assert together == 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_a_matrix_across_coefficients(storage, tmp_path):
    """Subspace images of some slices: the coefficients' lines meet in one block."""
    op, x = made_of("slices, basis", storage)
    y, together = ran(op, x, tmp_path)
    assert together == 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("plane", [(16, 16), (32, 16), (24, 40)])
def test_cartesian_lines_with_a_solvers_sum(plane, tmp_path):
    op, x = at_its_own_size(5, 3, *plane)
    p, parts = complexes(*x.shape, generator=None), torch.zeros(7, dtype=torch.float64)
    ends = Ends(p.data_ptr(), parts.data_ptr(), 0.5, p.numel(), len(parts), 0)
    y, together = ran(op, x, tmp_path, ends)
    assert together == 1 and ends.done == 1
    want = op(x) + 0.5 * p
    assert (y - want).norm() / want.norm() < 1e-5
    dot = (p.conj().to(torch.complex128) * want).real.sum()
    assert abs(parts.sum() / dot - 1) < 1e-5


def test_left_alone(tmp_path, monkeypatch):
    """MRLANG_PLANES=0, and one image of one coil."""
    monkeypatch.setenv("MRLANG_PLANES", "0")
    op, x = made_of("slices")
    y, together = ran(op, x, tmp_path)
    assert together == 0
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5
