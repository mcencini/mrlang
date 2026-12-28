"""The kernels of lines (EmitLines.cpp) against the products they are written for.

Each form that tools/build_lines.py writes a kernel for gets sizes and numbers from its
text alone (line_units.py).  The processor runs the kernel (card_on_host), denotation.py
says in plain sums what the product means.  A kernel may answer that a size is not for
it, and then a plain one takes over; what it does take has to be right.
A fixed sample runs here; ``MRLANG_LINE_UNITS=first:last`` takes others, of all forms in
a shuffled order.
"""

import ctypes
import os
import pathlib
import random
import re
import shutil
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "tests"), str(ROOT / "tools")]

import build_lines  # noqa: E402
import card_on_host  # noqa: E402
from denotation import Meaning  # noqa: E402
from line_units import NoSizes, numbers  # noqa: E402
from test_denotation import OPT, rewritten  # noqa: E402
from test_lowering import _memref, exact  # noqa: E402

if not OPT.exists() or not shutil.which("g++"):
    pytest.skip("needs mrlang-opt and g++", allow_module_level=True)

FIRST, LAST = map(int, os.environ.get("MRLANG_LINE_UNITS", "0:24").split(":"))
TRIES = 5


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    """All kernels, each beside the text of its product."""
    work = tmp_path_factory.mktemp("units")
    found = build_lines.emitted(work)
    assert len(found) > 1000
    return found


def product(unit):
    return rewritten(unit.with_suffix(".mlir").read_text())[unit.stem]


def sized(f, tries=TRIES):
    """What to run a product on, some sizes each."""
    out = []
    for seed in range(tries):
        try:
            out.append(numbers(f, np.random.default_rng(seed)))
        except NoSizes:
            continue
    return out


def run(lib, name, given, onto):
    """The kernel's answer, or None where the sizes are not for it."""
    y = np.full(onto, np.nan, np.complex64)
    args = []
    for a in (*given, y):
        args += _memref(a) if isinstance(a, np.ndarray) else [ctypes.c_int64(a)]
    return None if getattr(lib, name)(*args) else y


def off(f, y, given):
    want = Meaning(f, [*map(exact, given), None], {}, 0).result
    return np.abs(y - want).max() / max(np.abs(want).max(), 1e-2)


def allowed(f):
    """Maps that may be rounded are kept in 16 bits a part for the while."""
    return 2e-3 if any(s.attrs.get("rounded") for s in f.steps) else 3e-5


def compare(units, out, tries=TRIES):
    """(wrong, how many ran, names that took none of their sizes)."""
    known = [(u, f, s) for u in units for f in [product(u)] if (s := sized(f, tries))]
    wrong, ran, idle = [], 0, []
    lib = card_on_host.lines(out, *[u for u, _, _ in known], fibers=True)
    for u, f, some in known:
        took = 0
        for given, onto in some:
            before = [np.copy(a) for a in given]
            y = run(lib, u.stem, given, onto)
            same = all(np.array_equal(a, b) for a, b in zip(given, before, strict=True))
            if y is not None:
                took += 1
                error = off(f, y, given)
            if (
                not same or y is not None and not error < allowed(f)
            ):  # nan is wrong, too
                shapes = [np.shape(a) or a for a in given]
                wrong.append((u.stem, shapes, onto, error if same else "input changed"))
        ran += took
        if not took:
            idle.append(u.stem)
    return wrong, ran, idle


GROUPS = [range(k, min(k + 8, LAST)) for k in range(FIRST, LAST, 8)]


@pytest.mark.parametrize("some", GROUPS, ids=str)
def test_a_line_kernel_is_its_product(units, some, tmp_path):
    order = sorted(units)
    random.Random(1).shuffle(order)
    wrong, ran, idle = compare(order[some.start : some.stop], tmp_path)
    print(f"{ran} runs; none taken: {idle}")
    assert not wrong, wrong[:8]
    assert ran >= 8


@pytest.fixture(scope="module")
def convolution(units, tmp_path_factory):
    """The text of a zero-filled convolution of a volume, and its kernel."""
    steps = "pad adjoint fft adjoint multiply fft pad compose apply".split()
    for unit in units:
        text = unit.with_suffix(".mlir").read_text()
        if re.findall(r"= mri\.(\w+)", text) == steps and "0, 1, 2>}" in text:
            break
    else:
        raise AssertionError("no such form")
    out = tmp_path_factory.mktemp("convolution")
    lib = card_on_host.lines(out, unit, fibers=True)
    f = rewritten(text)[unit.stem]
    return text, f, lambda given, onto: run(lib, unit.stem, given, onto)


def convolved(small, crop):
    """Its arguments: an image, a function, what the pads are told."""
    rng = np.random.default_rng(3)
    big = (16, 8, 12)
    x = rng.normal(size=small) + 1j * rng.normal(size=small)
    function = rng.normal(size=big)
    return [
        x.astype(np.complex64),
        function.astype(np.float32),
        *crop,
        *big,
        *small,
        *big,
    ]


def test_other_sizes_after_than_before_are_not_for_a_kernel(convolution):
    """The kernel takes its sizes from one pad.  With a smaller image after than before
    it wrote behind the end of the output."""
    _, f, kernel = convolution
    given = convolved((8, 4, 6), (8, 4, 6))
    assert off(f, kernel(given, (8, 4, 6)), given) < 3e-6
    for crop in ((6, 3, 4), (8, 4, 5), (16, 8, 12)):
        assert kernel(convolved((8, 4, 6), crop), crop) is None


def test_a_fault_would_be_noticed(convolution):
    """The same kernel against a convolution with its transform the other way round."""
    text, f, kernel = convolution
    given = convolved((8, 4, 6), (8, 4, 6))
    turned = text.replace("0, 1, 2>}", "0, 1, 2>, inverse}")
    assert turned != text
    (other,) = rewritten(turned).values()
    assert off(other, kernel(given, (8, 4, 6)), given) > 0.1
