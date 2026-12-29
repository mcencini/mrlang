"""The card's kernels for regular patterns (runtime/cuda/lines/fold.cuh),
compiled for the CPU: against the normal with whole transforms."""

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _compile, _counts, _lattice, _layout, _runtime
from mrlang._apply import _memref
from mrlang._coils import Made, kernels_to_maps
from mrlang._linop import _product, resolved
from test_frontend import _against_the_plain_way, _host_line_kernel
from test_lattice import CASES, problem

LANES = pathlib.Path(__file__).with_name("lanes_on_host.h")
LINES = LANES.parents[2] / "runtime" / "cuda" / "lines"
ONE_PASS = [name for name in CASES if name not in ("partial twice", "odd")]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("MRLANG_SHORT", "1")
    monkeypatch.setenv("MRLANG_JIT", "1")


@pytest.fixture(scope="module", params=["a thread a block", "a thread a place"])
def passes(request, tmp_path_factory):
    """fold.cu compiled once, its blocks run by one thread, or by as many as a
    card has, which meet where a card's do."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None or not LINES.is_dir():
        pytest.skip("needs c++ and the sources")
    made = tmp_path_factory.mktemp("fold") / "fold.o"
    flags = ["-O1", "-std=c++17", "-fPIC", f"-I{LINES}"]
    if request.param == "a thread a place":
        flags += ["-pthread", "-include", str(LANES)]
    run = [cxx, *flags, "-x", "c++", "-c", str(LINES / "fold.cu"), "-o", str(made)]
    subprocess.run(run, check=True)
    return made


def made_for(name, storage, passes, tmp_path):
    shape, mask = CASES[name]
    maps, x = problem(shape, storage)
    A = mr.Sense(maps, mask=mask, storage=storage)
    short = _lattice.stand_in(A.N, torch.device("cpu"))
    assert short is not A.N
    made = _host_line_kernel(short, tmp_path, more=(passes,))
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    return A, x, made


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("name", ONE_PASS)
def test_one_pass_is_the_same_normal(name, storage, passes, tmp_path):
    A, x, made = made_for(name, storage, passes, tmp_path)
    _against_the_plain_way(A.N, made, x, None, ends=True)


@pytest.mark.parametrize("name", ["many places", "seven places"])
def test_more_coils_than_registers(name, passes, tmp_path):
    """Any number of places: the coils go in groups, which add up in the image."""
    shape, mask = CASES[name]
    torch.manual_seed(0)
    maps = torch.randn(37, *shape, dtype=torch.complex64)
    A = mr.Sense(maps, mask=mask)
    short = _lattice.stand_in(A.N, torch.device("cpu"))
    assert short._factors()[-2].many == (24 if name == "many places" else 7)
    made = _host_line_kernel(short, tmp_path, more=(passes,))
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    x = torch.randn(shape, dtype=torch.complex64)
    _against_the_plain_way(A.N, made, x, None, ends=True)


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.parametrize(
    "name, coils, held",
    [
        ("one axis", 20, True),  # nothing transformed: a thread has every coil
        ("shifted", 20, True),
        ("shifted by part of a place", 20, True),  # and so has the one pass
        ("partial, partitions", 1, True),  # three passes, the room holds every coil
        ("partial, partitions", 10, False),
        ("many places", 12, True),
        ("many places", 20, False),
    ],
)
def test_the_answer_lies_where_the_image_did(name, coils, held, tmp_path):
    """Where the room of the three passes does not hold every coil (``held``), all coils
    go through some of the short lines, which leaves the image to the others.  On a card
    with more processors than so few lines keep at work the coils go in groups instead,
    each of which reads the image, and the kernel says so."""
    shape, mask = CASES[name]
    torch.manual_seed(1)
    maps = torch.randn(coils, *shape, dtype=torch.complex64)
    x = torch.randn(shape, dtype=torch.complex64)
    A = mr.Sense(maps, mask=mask)
    short = _lattice.stand_in(A.N, torch.device("cpu"))
    unit, weights = card_on_host.emitted(short, tmp_path)
    lib, given, want = card_on_host.lines(tmp_path, unit), _arguments(weights), A.N(x)

    def run(x, y):
        return lib.k(*_memref(x), *given, *_memref(y))

    def right(y):
        return (y - want).norm() < 1e-6 * want.norm()

    for processors in (0, 1000):  # a library keeps the number once it is not 0
        lib.card_is(processors)
        y = torch.full_like(x, 7)
        lib.mrlang_lines_tune(9, 1)
        can = run(x, y)
        lib.mrlang_lines_tune(9, 0)
        assert (y == 7).all()  # asked, it does nothing
        assert can == 16 | 2 | int(held or not processors)
        assert run(x, y) == 0 and right(y)
        if can & 1:
            y = x.clone()
            assert run(y, y) == 0 and right(y)
        y = x.clone()
        lib.mrlang_lines_tune(6, 1)
        assert run(x, y) == 0 and right(y - x)
        lib.mrlang_lines_tune(6, 0)


def _arguments(weights) -> list:
    given: list = []
    for w in map(resolved, weights):
        given += _memref(w) if isinstance(w, torch.Tensor) else [ctypes.c_int64(w)]
    return given


def _as_a_processor(op, x, want, tmp_path):
    """The kernel of ``op`` that a processor's library has, which puts its
    answer down, or adds it to what a solver keeps."""
    made = _host_line_kernel(op, tmp_path, define=["MRLANG_LINES_LIBRARY"])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    x = x.contiguous()
    given = _arguments(weights)
    y = torch.full_like(x, 7)
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert (y - want).norm() / want.norm() < 1e-6


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("name", [n for n in CASES if n != "partial twice"])
def test_a_processor_takes_a_few_places_through_all_coils(name, storage, tmp_path):
    """Any length, as its transform is the library's."""
    shape, mask = CASES[name]
    maps, x = problem(shape, storage)
    A = mr.Sense(maps, mask=mask, storage=storage)
    short = _lattice.stand_in(A.N, torch.device("cpu"))
    assert short is not A.N
    _as_a_processor(short, x, _whole(A.N, x), tmp_path)


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("name", [n for n in CASES if n != "partial twice"])
def test_a_plane_for_every_place_along_the_readout(name, storage, tmp_path):
    """The order in which a solve goes through a few places at a time."""
    shape, mask = CASES[name]
    maps, x = problem(shape, storage)
    A = mr.Sense(maps, mask=mask, storage=storage)
    flat = _layout._flat(A.N)
    assert flat.order[0] == 2
    some = flat.room(4, "cpu")
    flat.fill(some, 1)
    op = flat.around(some, flat.between)
    short = _lattice.stand_in(op, torch.device("cpu"))
    assert short is not op
    x = x.permute(flat.order)[1:5]
    _as_a_processor(short, x, _whole(op, x.contiguous()), tmp_path)


def _on_ramps(name, symmetric=True, kernels=None):
    """The encoding of a case with its samples on ramps, and the kernel of its normal:
    the convolution along the readout goes into the fold's."""
    shape, mask = CASES[name]
    maps, x = problem(shape)
    if kernels is not None:
        maps = kernels_to_maps(kernels, shape)
    A = mr.Sense(maps, mask=mask)
    n = shape[-1]
    grid = (torch.arange(n) - n // 2).to(torch.float64) / n
    end = 1.4 if symmetric else 1.3
    taken = 0.5 * torch.sin(torch.linspace(-1.4, end, 2 * n, dtype=torch.float64))
    E = mr.RampResampling(grid, taken, n, A.oshape, regularization=0) @ A
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_runtime, "line_kernel", lambda *_: True)
        short = _lattice._convolved(E.N, torch.device("cpu"))
    try:
        want, got = E.H(E(x)), short(x)
    except (mr.MissingKernel, _compile.CompileError):  # of the fold's plain product
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    assert (got - want).norm() < 1e-6 * want.norm()
    return x, short, want


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("name", [n for n in CASES if n != "partial twice"])
def test_ramps_are_a_convolution_of_the_folded_lines(name, symmetric, tmp_path):
    x, short, want = _on_ramps(name, symmetric)
    _as_a_processor(short, x, want, tmp_path)


@pytest.mark.parametrize("coils", [1, 6])
@pytest.mark.parametrize(
    "name", [n for n in CASES if n != "partial twice" and len(CASES[n][0]) == 3]
)
def test_ramps_with_maps_made_in_the_kernel(name, coils, tmp_path):
    """The convolution was left out."""
    g = torch.Generator().manual_seed(6)
    kernels = torch.randn(coils, 3, 4, 5, dtype=torch.complex64, generator=g)
    x, short, want = _on_ramps(name, kernels=kernels)
    M = Made(mr.CoilKernels(kernels, CASES[name][0]))
    made = _product([M.H, *short._factors()[1:-1], M])
    _as_a_processor(made, x, want, tmp_path)


@pytest.mark.parametrize("name", [n for n in CASES if n != "partial twice"])
def test_the_card_convolves_the_sums_it_keeps(name, passes, tmp_path):
    """One set of folds: between its first two passes.  Several: on the acquired lines,
    between two halves of the one pass.  A length it cannot transform: neither."""
    x, short, want = _on_ramps(name)
    made = _host_line_kernel(short, tmp_path, more=(passes,))
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    if name == "odd":
        y = torch.full_like(x, 7)
        assert fn(*_memref(x), *_arguments(weights), *_memref(y)) == 1
        assert (y == 7).all()
        return
    _against_the_plain_way(short, made, x, None, ends=True)


def _whole(op, x):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MRLANG_SHORT", "0")
        return op(x)


def test_a_length_it_cannot_transform_is_left_to_the_plain_kernel(passes, tmp_path):
    """Five lines: 1, with nothing written, and the caller runs the plain one."""
    _, x, (fn, weights) = made_for("odd", None, passes, tmp_path)
    y = torch.full_like(x, 7)
    assert fn(*_memref(x), *(a for w in weights for a in _memref(w)), *_memref(y)) == 1
    assert (y == 7).all()


def test_weights_along_both_axes_have_no_such_kernel(passes, tmp_path):
    with pytest.raises(AssertionError, match="did not take"):
        made_for("partial twice", None, passes, tmp_path)


def test_the_choice_asks_the_kernels_what_they_take(passes, tmp_path, monkeypatch):
    """A shift by a part of a place folds only where one of them takes it."""
    built = tmp_path / "folds.so"
    cxx = shutil.which("c++") or shutil.which("g++")
    link = ["-shared", "-Wl,-undefined,dynamic_lookup"]
    link = link if sys.platform == "darwin" else ["-shared", *card_on_host.LOADABLE]
    # What another unit of the library has: its tables, which nothing asks for here.
    rest = tmp_path / "rest.cpp"
    rest.write_text(
        '#include "transform.h"\nnamespace mrlang_lines {\n'
        "const cplx *twiddles(unsigned) { return nullptr; }\n}\n"
    )
    given = ["-fPIC", f"-I{LINES}", str(rest), str(passes)]
    run = [cxx, *link, "-pthread", *given, "-o", str(built)]
    subprocess.run(run, check=True)
    card = ctypes.CDLL(str(built), mode=ctypes.RTLD_LOCAL | getattr(os, "RTLD_LAZY", 0))
    monkeypatch.setattr(_runtime, "lines", lambda: card)
    assert _runtime.folds(1, 8, 62, True)
    assert _runtime.folds(3, 2, 64, True)
    assert _runtime.folds(1, 24, 36, True)  # any number of places
    assert not _runtime.folds(3, 5, 62, True)  # two folds of these have no kernel
    assert not _runtime.folds(3, 2, 512, True)  # more places than threads
    monkeypatch.setattr(_runtime, "lines", lambda: None)
    assert not _runtime.folds(1, 8, 62, True)


def test_the_cost_counts_the_passes():
    """Nothing transformed: the image in and out and every map once.  With short
    lines left: the image read twice and written once for a few coils, every map
    twice, the sums four times.  Never a bank of coil images."""
    for name, passes in (("shifted", 1), ("partial", 3), ("many places", 3)):
        shape, mask = CASES[name]
        maps, _ = problem(shape, None)
        A = mr.Sense(maps, mask=mask)
        short = _lattice.stand_in(A.N, torch.device("cpu"))
        (only,) = _counts.lines(short)
        image, coils = maps[0].numel() * 8, len(maps)
        places = short._factors()[-2].many
        want = 2 * image + coils * image
        if passes == 3:
            times = -(-coils // min(coils, places // 2 if places >= 4 else 1))
            want = 3 * times * image + 2 * coils * image + 4 * coils * image // places
        assert only.moved == want
        assert len(_counts.lines(A.N)) > 1
