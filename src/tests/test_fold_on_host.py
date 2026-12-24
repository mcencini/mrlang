"""The card's one-pass kernels for regular patterns (runtime/cuda/lines/fold.cuh),
compiled for the CPU: against the normal with whole transforms."""

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys

import mrlang as mr
import pytest
import torch
from mrlang import _cost, _counts, _lattice, _runtime
from mrlang._apply import _memref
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


@pytest.mark.parametrize("way", ["1", "3"])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("name", ONE_PASS)
def test_it_is_the_same_normal(name, storage, way, passes, tmp_path, monkeypatch):
    if way == "3" and name not in ("partial", "partial, partitions"):
        pytest.skip("runs in one pass whatever is asked")
    monkeypatch.setenv("MRLANG_FOLD", way)
    A, x, made = made_for(name, storage, passes, tmp_path)
    _against_the_plain_way(A.N, made, x, None, ends=True)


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
    """Off for a shift by a part of a place, unless the one pass takes it."""
    monkeypatch.delenv("MRLANG_SHORT")
    built = tmp_path / "folds.so"
    cxx = shutil.which("c++") or shutil.which("g++")
    link = ["-shared", "-Wl,-undefined,dynamic_lookup"]
    link = link if sys.platform == "darwin" else ["-shared"]
    run = [cxx, *link, "-pthread", str(passes), "-o", str(built)]
    subprocess.run(run, check=True)
    card = ctypes.CDLL(str(built), mode=ctypes.RTLD_LOCAL | os.RTLD_LAZY)
    monkeypatch.setattr(_runtime, "lines", lambda: card)
    assert _runtime.folds(1, 8, 62, True)
    assert _runtime.folds(3, 2, 64, True)
    assert not _runtime.folds(1, 7, 62, True)  # no kernel for seven places
    assert not _runtime.folds(1, 2, 512, True)  # more places than threads
    assert _cost.shortened(torch.device("cuda"), False, True)
    assert not _cost.shortened(torch.device("cuda"), False, False)
    monkeypatch.setattr(_runtime, "lines", lambda: None)
    assert not _runtime.folds(1, 8, 62, True)


def test_the_cost_counts_one_pass():
    """The image in and out and every map once, no bank of coil images."""
    shape, mask = CASES[ONE_PASS[0]]
    maps, _ = problem(shape, None)
    A = mr.Sense(maps, mask=mask)
    (only,) = _counts.lines(_lattice.stand_in(A.N, torch.device("cpu")))
    image = maps[0].numel() * 8
    assert only.moved == 2 * image + maps.numel() * 8
    assert len(_counts.lines(A.N)) > 1
