"""Slices kept in the card's cache (runtime/cuda/lines/plane.cuh), on the CPU: every
block of the launch at once, a thread of the card a thread here."""

import ctypes
import re

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._apply import _memref
from mrlang._layout import _Lines
from mrlang._linop import keep_places, resolved
from mrlang._native import Ends
from test_columns_on_host import cplx
from test_descent_on_host import differences
from test_frontend import _host_line_kernel, ctypes_int
from test_many_images import complexes, made_of
from test_series_on_host import hermitian, with_matrix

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


def ran(op, x, tmp_path, ends=None, processors=2, define=(), parts=False):
    """The product by the generated kernel, and how many launches of all blocks, on a
    card with so many ``processors``."""
    if _host_line_kernel(op, tmp_path) is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    (unit,) = tmp_path.glob("*.cu")
    lib = card_on_host.lines(tmp_path, unit, define=define, parts=parts)
    made = _host_line_kernel(op, tmp_path)
    args = []
    for w in map(resolved, made[1]):
        args += _memref(w) if torch.is_tensor(w) else [ctypes_int(w)]
    y = torch.ones(*op.oshape, dtype=x.dtype)
    if ends is not None:
        lib.mrlang_lines_ends(ctypes.byref(ends))
    lib.card_is(processors)
    before = lib.card_ran_together()
    assert getattr(lib, made[0].__name__)(*_memref(x), *args, *_memref(y)) == 0
    return y, lib.card_ran_together() - before


def test_a_kernel_says_when_the_driver_refuses_it(tmp_path):
    """Its answer is 4 and the plain kernel runs: not an image of zeros."""
    op, x = made_of("slices", None)
    if _host_line_kernel(op, tmp_path) is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    (unit,) = tmp_path.glob("*.cu")
    lib = card_on_host.lines(tmp_path, unit)
    name, given = _host_line_kernel(op, tmp_path)
    args = []
    for w in map(resolved, given):
        args += _memref(w) if torch.is_tensor(w) else [ctypes_int(w)]
    product = getattr(lib, name.__name__)
    y = torch.ones_like(x)
    answers = []
    for refuses in (0, 1, 0):
        lib.card_refuses(refuses)
        answers.append(product(*_memref(x), *args, *_memref(y)))
    assert answers == [0, 4, 0]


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
    y, together = ran(op, x, tmp_path, processors=3)
    assert together == 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


def subspace(kind):
    """Cartesian samples: frames of coefficients, each with a matrix of its own, or
    slices whose matrix is kept where there are samples."""
    g = torch.Generator().manual_seed(6)
    coils, rank, items, plane = 2, 3, 2, (16, 12)
    entries = rank * (rank + 1) // 2
    if kind == "frames":
        image, axis = (rank, items, *plane), 1
        maps = complexes(coils, 1, *image[1:], generator=g)
        table, places = torch.rand(entries, items, *plane, generator=g), None
    else:
        image, axis = (items, rank, *plane), 2
        maps = complexes(coils, items, 1, *plane, generator=g)
        table = torch.rand(entries, *plane, generator=g)
        table, places = keep_places(table, torch.rand(*plane, generator=g) < 0.4)
    wide = (coils, *image)
    C = mr.Coils(maps, image)
    F = mr.FFT(wide, axes=(3, 4))
    K = mr.Mix(table, wide, axis=axis, packed=True, places=places)
    return C.H @ F.H @ K @ F @ C, complexes(*image, generator=g)


@pytest.mark.parametrize("kind", ["frames", "samples"])
def test_other_orders_of_a_matrix(kind, tmp_path):
    op, x = subspace(kind)
    y, together = ran(op, x, tmp_path, processors=3)
    assert together == 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("plane", [(16, 16), (32, 16), (24, 40), (44, 52)])
def test_cartesian_lines_with_a_solvers_sum(plane, tmp_path):
    op, x = at_its_own_size(5, 3, *plane)
    p, parts = complexes(*x.shape, generator=None), torch.zeros(7, dtype=torch.float64)
    ends = Ends(p.data_ptr(), parts.data_ptr(), 0.5, p.numel(), len(parts), 0)
    grid, curved = differences(p.shape)  # total variation's
    ends.rho, ends.grid = 0.4, ctypes.addressof(grid)
    y, together = ran(op, x, tmp_path, ends, {16: 2, 40: 3, 52: 7}[plane[1]])
    assert together == 1 and ends.done == 1
    want = op(x) + 0.5 * p + 0.4 * curved(p)
    assert (y - want).norm() / want.norm() < 1e-5
    dot = (p.conj().to(torch.complex128) * want).real.sum()
    assert abs(parts.sum() / dot - 1) < 1e-5


@pytest.mark.parametrize("define", [(), ("MRLANG_PLANE_LENGTHS(X)=",)])
def test_lengths_with_a_kernel_of_their_own(define, tmp_path):
    """Their lines skip shared memory at the ends (straight.h); and the general way."""
    op, x = at_its_own_size(1, 2, 128, 128)
    y, together = ran(op, x, tmp_path, processors=8, define=define)
    assert together >= 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("columns", [4, 6])
def test_narrow_columns(columns, tmp_path):
    """As large images have them: the rest of an image's columns in the last block."""
    op, x = at_its_own_size(4, 2, 24, 16)
    narrow = [f"MRLANG_PLANE_COLUMNS={columns}"]
    y, together = ran(op, x, tmp_path, define=narrow)
    assert together >= 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("eighths", [0, 5])
def test_maps_with_room_for_some_rows(eighths, tmp_path, monkeypatch):
    """The other rows' maps are read a second time on the way back."""
    monkeypatch.setenv("MRLANG_PLANES_KEPT", str(eighths))
    op, x = at_its_own_size(3, 3, 24, 16)
    y, together = ran(op, x, tmp_path)
    assert together >= 1
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("kind", ["one image", "zero-filled", "basis"])
def test_an_image_held_in_registers_or_read_for_every_coil(kind, tmp_path, monkeypatch):
    """The same answer to the bit, whichever way."""
    if kind == "one image":
        op, x = at_its_own_size(3, 3, 24, 16)
    else:
        op, x = made_of("slices" if kind == "zero-filled" else "slices, basis", None)
    found = []
    for held in "10":
        monkeypatch.setenv("MRLANG_PLANES_HELD", held)
        (tmp_path / held).mkdir()
        y, together = ran(op, x, tmp_path / held, processors=3)
        assert together >= 1
        found.append(y)
    want = op(x)
    assert (found[0] - want).norm() / want.norm() < 1e-5
    assert torch.equal(*found)


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("places", [5, 40])
def test_places_along_the_readout(places, storage, tmp_path, monkeypatch):
    """A volume with a pattern alike along its last axis: a few places at a time are
    brought in front of their planes, here small as they are."""
    monkeypatch.setenv("MRLANG_PLANES", "1")
    g = torch.Generator().manual_seed(7)
    shape, coils = (24, 16, places), 3
    maps, x = complexes(coils, *shape, generator=g), complexes(*shape, generator=g)
    C = mr.Coils(maps, shape, storage=storage)
    F = mr.FFT(C.oshape, axes=(1, 2), centred=False)
    K = _Lines((torch.rand(24, 16, 1, generator=g) < 0.4).float(), C.oshape)
    op = C.H @ F.H @ K @ F @ C
    y, together = ran(op, x, tmp_path)
    assert together > 1  # rounds
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("planes", [True, False])
@pytest.mark.parametrize(
    "kind",
    ["slices", "slices, basis", "volume", "readout", "forward", "wave", "cine"],
)
def test_a_unit_compiled_in_parts(kind, planes, tmp_path, monkeypatch):
    """As in the library: every launch is in one of its parts, and in no other."""
    monkeypatch.setenv("MRLANG_PLANES", str(int(planes)))
    g = torch.Generator().manual_seed(8)
    if kind.startswith("slices"):
        op, x = made_of(kind)
    else:
        shape = (16, 12, 8)
        C = mr.Coils(complexes(2, *shape, generator=g), shape)
        axes = {"readout": (1, 2), "cine": (2,)}.get(kind, (1, 2, 3))
        F = mr.FFT(C.oshape, axes=axes, centred=False)
        w = torch.rand(*shape[:2], 8 if len(axes) == 3 else 1, generator=g)
        K = mr.Diagonal(w, C.oshape) if len(axes) == 3 else _Lines(w, C.oshape)
        op, x = C.H @ F.H @ K @ F @ C, complexes(*shape, generator=g)
        if kind == "forward":  # its passes one after the other, no planes
            op = F @ C
        if kind == "wave":  # and with one that goes there and back
            psf = mr.wave_psf(24, shape[:2], 4.0, 18000.0, 8, 5.0, 0.1)
            mask = (torch.rand(*shape[:2], 1, generator=g) < 0.5).float()
            op = mr.Wave(complexes(2, *shape, generator=g), 24, psf, mask=mask).N
    y, together = ran(op, x, tmp_path, processors=3, parts=True)
    assert (together > 0) == (planes and kind.startswith(("slices", "readout")))
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


def test_products_share_their_passes(tmp_path):
    """A weight more at the image changes the first and the last pass alone; what the
    two products have in common is compiled once."""
    build = card_on_host.build_lines()
    op, _ = made_of("slices")
    *_, x = op._factors()
    phase = mr.Diagonal(
        complexes(*x.ishape[-2:], generator=torch.Generator()), x.ishape
    )
    units, launches = [], []
    for k, product in enumerate((op, phase.H @ op @ phase)):
        folder = tmp_path / str(k)
        folder.mkdir()
        unit, _ = card_on_host.emitted(product, folder)
        units.append(unit.rename(tmp_path / f"k{k}.cu"))
        launches.append(set(build.LAUNCH.findall(units[-1].read_text())))
    apart = build.passes_apart(units, tmp_path)
    assert launches[0] & launches[1]
    assert len(apart) == 2 + len(launches[0] | launches[1])
    assert [k for _, k in build.parts(apart[0], None)] == [0]


@pytest.mark.parametrize("sets", [1, 2], ids=["coefficients", "slices too"])
def test_a_matrix_along_the_lines_compiled_in_parts(sets, tmp_path):
    """The same for the kernels of whole readouts with a basis: one a rank, a number of
    sets of maps and a kind of length."""
    rank, shape = 4, (4, 2, 12, 8)
    maps = cplx(3, sets, 1 if sets > 1 else 2, *shape[2:])
    packed, w = hermitian(rank, *shape[1:3], 1, real=sets == 1)
    op, x = with_matrix(maps, packed, shape, each=sets > 1), cplx(*shape, seed=1)
    y, _ = ran(op, x, tmp_path, parts=True)
    maps = maps.repeat_interleave(rank // sets, 1) if sets > 1 else maps
    k = torch.fft.fft((maps * x).to(torch.complex128), dim=3)
    k = torch.einsum("ij...,cj...->ci...", w.to(k.dtype), k)
    want = (maps.conj() * torch.fft.ifft(k, dim=3)).sum(0)
    assert (y - want).norm() / want.norm() < 1e-6


def test_left_alone(tmp_path, monkeypatch):
    """MRLANG_PLANES=0, and one image of one coil."""
    monkeypatch.setenv("MRLANG_PLANES", "0")
    op, x = made_of("slices")
    y, together = ran(op, x, tmp_path)
    assert together == 0
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


def test_left_alone_where_blocks_would_wait(tmp_path):
    """Ten blocks for five slices on a card that holds eighty: passes over all
    of them keep every processor at work."""
    op, x = at_its_own_size(5, 3, 16, 16)
    y, together = ran(op, x, tmp_path, processors=40)
    assert together == 0
    want = op(x)
    assert (y - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize(
    "kept, scale",
    [("rounded", 1), ("rounded", 1e-12), ("rounded", 1e9), ("given", 1), ("half", 1)],
)
def test_readouts_turned_in_front_of_their_planes(kept, scale, tmp_path, monkeypatch):
    """The maps of a few places are packed into 32 bits a number, whatever their
    size, where the solver allows that (columns.cuh); planes, small as they are."""
    monkeypatch.setenv("MRLANG_PLANES", "1")
    g = torch.Generator().manual_seed(7)
    shape, coils = (16, 24, 40), 3
    maps = scale * complexes(coils, *shape, generator=g)
    maps[:, 3:5] = 0  # outside the object
    half = torch.bfloat16 if kept == "half" else None
    C = mr.Coils(maps, shape, storage=half)
    F = mr.FFT(C.oshape, axes=(1, 2), centred=False)
    K = _Lines((torch.rand(*shape[:2], 1, generator=g) < 0.4).float(), C.oshape)
    R = C.rounded() if kept == "rounded" else C
    op = R.H @ F.H @ K @ F @ R
    x = complexes(*shape, generator=g)
    y, together = ran(op, x, tmp_path)
    assert together > 0
    want = (C.H @ F.H @ K @ F @ C)(x) / scale**2
    y /= scale**2
    off = (y - want).norm() / want.norm()
    assert 2e-5 < off < 4e-4 if kept == "rounded" else off < 2e-6
    assert (y[3:5] == 0).all()
    # Rounded alike there and back: solvers and implicit gradients need that.
    assert abs(torch.vdot(x.ravel(), y.ravel()).imag) < 1e-6 * x.norm() * y.norm()


def test_units_that_share_a_pass_share_what_it_touches():
    """The linker keeps one unit's copy of a pass that several have.  A variable of each
    unit's own would be that unit's in it, and another's in the loop around it: threads
    then added to one image without waiting for each other."""
    lines = card_on_host.RUNTIME / "cuda" / "lines"
    own = r"^static (?!const|inline|_assert)[\w ]*\w+[ *&]+\w+( = [^()]*|\{.*\})?;"
    found = {f.name: re.findall(own, f.read_text(), re.M) for f in lines.glob("*.cuh")}
    assert not any(found.values()), found
