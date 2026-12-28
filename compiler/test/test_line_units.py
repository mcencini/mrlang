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
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "tests"), str(ROOT / "tools")]

import build_lines  # noqa: E402
import card_on_host  # noqa: E402
from denotation import Meaning  # noqa: E402
from line_units import NoSizes, Samples, numbers  # noqa: E402
from test_denotation import OPT, rewritten  # noqa: E402
from test_lowering import _levels, _memref, exact, runtime  # noqa: E402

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


ABLE, IN_PLACE, ADDS = 16, 1, 2  # what a kernel says it can (lines.cuh)
OFF_CARD = "#ifndef __CUDACC__\n\tif (queried())"
KEEP, ASK = 6, 9  # mrlang_lines_tune


class Told(ctypes.Structure):
    """``MrlangSamples`` (runtime/cuda/lines/samples.h): how a kernel reads samples off
    its grid and spreads them, which here are plain matrices."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("self", "gather", "spread")),
        ("count", ctypes.c_int64),
        ("size", ctypes.c_int64 * 3),
        *((n, ctypes.c_void_p) for n in ("touched", "grid", "between")),
    ]

    def __init__(self, samples):
        m, v = samples.matrix.shape
        used = samples.matrix.any(0)  # nothing else is written on the way there
        matrix = samples.matrix[:, used]

        def at(p, n):
            of = ctypes.cast(p, ctypes.POINTER(ctypes.c_float))
            return np.ctypeslib.as_array(of, (2 * n,)).view(np.complex64)

        def by(w, row, each):
            w = at(w, m) if w else 1
            return w * at(row, m // each).repeat(each) if row else w

        def gather(_, w, row, each, grid, out, add, stream):
            y = matrix @ at(grid, v)[used] * by(w, row, each)
            at(out, m)[:] = y + at(out, m) if add else y
            return 0

        def spread(_, w, row, each, given, grid, stream):
            y = at(given, m) * np.conj(by(w, row, each))
            at(grid, v)[used] += (y @ matrix.conj()).astype(np.complex64)
            return 0

        c, p, n = ctypes.c_int, ctypes.c_void_p, ctypes.c_int64
        self.kept = (
            ctypes.CFUNCTYPE(c, p, p, p, n, p, p, c, p)(gather),
            ctypes.CFUNCTYPE(c, p, p, p, n, p, p, p)(spread),
            np.full(v, np.nan, np.complex64),
            np.full(m, np.nan, np.complex64),
        )
        ways = (ctypes.cast(f, p) for f in self.kept[:2])
        touched = None if samples.touched is None else samples.touched.ctypes.data
        room = (a.ctypes.data for a in self.kept[2:])
        super().__init__(None, *ways, m, samples.size, touched, *room)


def run(lib, name, given, y, samples=None):
    """Into ``y``; whether the sizes are for the kernel."""
    if samples is not None:
        told_of = Told(samples)
        lib.mrlang_lines_samples(ctypes.byref(told_of))
    args = []
    for a in (*given, y):
        args += _memref(a) if isinstance(a, np.ndarray) else [ctypes.c_int64(a)]
    return getattr(lib, name)(*args)


def told(lib, what, *call):
    lib.mrlang_lines_tune(what, 1)
    try:
        return run(lib, *call)
    finally:
        lib.mrlang_lines_tune(what, 0)


def answers(lib, name, given, onto, strict=True, samples=None):
    """The kernel's answers, by how it was called: into an array of its own, and, where
    it says that it can, added to what is there, and where the input lies.  With
    ``strict`` it has to keep its word."""
    y = np.full(onto, np.nan, np.complex64)
    if run(lib, name, given, y, samples):
        return {}
    out = {"": y}
    can = ABLE | ADDS  # which one with samples is not asked
    if samples is None:
        can = told(lib, ASK, name, given, np.zeros(onto, np.complex64))
    can = can if can & ABLE else 0
    if can & ADDS:
        rng = np.random.default_rng(1)
        before = np.abs(y).max() * rng.normal(size=onto).astype(np.complex64)
        y = before.copy()
        code = told(lib, KEEP, name, given, y, samples)
        if not code or strict:
            out["added"] = np.full_like(y, np.nan) if code else y - before
    if can & IN_PLACE and given[0].shape == onto:
        y = given[0].copy()
        code = run(lib, name, [y, *given[1:]], y)
        if not code or strict:
            out["in place"] = np.full_like(y, np.nan) if code else y
    return out


def off(f, y, given, rows=None):
    want = Meaning(f, [*map(exact, given), None], {}, 0, rows=rows).result
    return np.abs(y - want).max() / max(np.abs(want).max(), 1e-2)


def allowed(f):
    """Maps that may be rounded are kept in 16 bits a part for the while."""
    return 2e-3 if any(s.attrs.get("rounded") for s in f.steps) else 3e-5


def on_a_card(units, out):
    small = ("MRLANG_GRID_LEAST=1",)  # else a small grid is left to cuFFT
    return card_on_host.lines(out, *units, define=small, fibers=True)


def on_a_processor(units, out):
    """As tools/build_lines.py builds them for one, with the threads and transforms of
    the runtime library."""
    level = _levels()[-1]
    if level not in LOADED:
        LOADED[level] = ctypes.CDLL(runtime(level), mode=ctypes.RTLD_GLOBAL)
    lines = ROOT / "runtime" / "cuda" / "lines"
    flags = "-O2 -std=c++17 -DMRLANG_LINES_LIBRARY -ffp-contract=fast -fno-math-errno"
    flags = [*flags.split(), "-fopenmp-simd", "-Wno-psabi", "-fPIC", "-pthread"]
    flags += [f"-march={level}", f"-I{lines}"]
    objects = []
    for unit in (*units, lines / "support.cu"):
        objects.append(out / f"{unit.stem}.o")
        run = [card_on_host.COMPILER, *flags, "-c", "-x", "c++", unit]
        card_on_host._compile(run, objects[-1])
    # The same name in every library: each has to find its own.
    link = [card_on_host.COMPILER, "-shared", "-Wl,-Bsymbolic", *objects]
    subprocess.run([*link, "-o", out / "lines_cpu.so"], check=True)
    return ctypes.CDLL(str(out / "lines_cpu.so"))


LOADED = {}
WAYS = {"card": on_a_card, "processor": on_a_processor}


def built_for(unit, way):
    """Whether a unit is one of the card's library, or of a processor's, and a product:
    the radial fits are loops."""
    if "mri.apply" not in unit.with_suffix(".mlir").read_text():
        return False
    if way == "processor":
        return build_lines.for_processors(unit)
    return '"made.cuh"' not in unit.read_text()  # which has no way for a card


def compare(units, out, tries=TRIES, way="card"):
    """(wrong, how many ran, names that took none of their sizes)."""
    units = [u for u in units if built_for(u, way)]
    known = [(u, f, s) for u in units for f in [product(u)] if (s := sized(f, tries))]
    wrong, ran, idle = [], 0, []
    lib = WAYS[way]([u for u, _, _ in known], out)
    for u, f, some in known:
        took = 0
        # What a card's compiler does not read is not said on a card.
        strict = way == "processor" or OFF_CARD not in u.read_text()
        for given, onto, rows in some:
            before = [np.copy(a) for a in given]
            samples = next((r for r in rows.values() if isinstance(r, Samples)), None)
            got = answers(lib, u.stem, given, onto, strict, samples)
            same = all(np.array_equal(a, b) for a, b in zip(given, before, strict=True))
            took += bool(got)
            errors = (
                {how: off(f, y, given, rows) for how, y in got.items()} if got else {}
            )
            if not same:
                errors["the input was changed"] = np.inf
            bad = {how: e for how, e in errors.items() if not e < allowed(f)}
            if bad:  # nan is, too
                wrong.append((u.stem, [np.shape(a) or a for a in given], onto, bad))
        ran += took
        if not took:
            idle.append(u.stem)
    return wrong, ran, idle


GROUPS = [range(k, min(k + 8, LAST)) for k in range(FIRST, LAST, 8)]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("some", GROUPS, ids=str)
def test_a_line_kernel_is_its_product(units, some, way, tmp_path):
    order = sorted(units)
    random.Random(1).shuffle(order)
    wrong, ran, idle = compare(order[some.start : some.stop], tmp_path, way=way)
    print(f"{ran} runs; none taken: {idle}")
    assert not wrong, wrong[:8]
    assert ran >= (8 if way == "card" else 1)


def test_samples_off_the_grid(units, tmp_path):
    """There, back and both, with a basis and without; the samples' side is a matrix."""
    some = [
        u for u in sorted(units) if "mri.grid" in u.with_suffix(".mlir").read_text()
    ]
    assert len(some) > 40
    some = some[:4]
    wrong, ran, idle = compare(some, tmp_path, tries=2)
    assert not wrong and not idle, wrong[:8]
    assert ran >= 2 * len(some) - 2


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
    return text, f, lambda given, onto: answers(lib, unit.stem, given, onto).get("")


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
