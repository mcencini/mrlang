"""The two readers of runtime/common/rules.h agree on factor descriptions.

The reference is the MLIR actually written by form(), independently of the
Python operator classes. Structural Lines admission is deliberately *not*
a test of all the emitter's other guards, or of kernel availability.
"""

import ctypes
import os
import pathlib
import random
import re
import shutil
import subprocess

import card_on_host
import pytest
import torch
from mrlang import _rules
from mrlang._algebra import Identity
from mrlang._coils import CoilKernels, Made
from mrlang._gridded import product, transform
from mrlang._linop import (
    FFT,
    Coils,
    Diagonal,
    Joint,
    Matrices,
    Mix,
    Pad,
    Ramp,
    RealPairs,
    RealPart,
    _simplest,
    form,
)
from mrlang._rigid import _DualRamp

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def exact_rules(tmp_path_factory):
    """Do not silently test an older checked-in native library."""
    source = ROOT / "runtime/cpu/rules.cpp"
    compiler = shutil.which("c++")
    if compiler is None or not source.exists():
        pytest.skip("native rules source and a C++ compiler are required")
    target = tmp_path_factory.mktemp("rules") / "rules.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            *card_on_host.LOADABLE,
            str(source),
            "-o",
            str(target),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(target))
    lib.mrlang_cpu_rules.restype = ctypes.c_int64
    lib.mrlang_cpu_rules.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return lib


@pytest.fixture
def native_rules(monkeypatch, exact_rules):
    monkeypatch.setattr(_rules, "rules_library", lambda: exact_rules)
    return exact_rules


def mlir_words(text):
    """Read the operator DAG (not the weight producers) in form()'s MLIR.

    Follow the value given to mri.apply, flatten compose/adjoint in
    application order, then read the attributes that described() uses.
    """
    ops = {
        name: (kind, body)
        for name, kind, body in re.findall(
            r"^\s*(%op\d+) = mri\.(\w+) (.*)$", text, flags=re.MULTILINE
        )
    }

    def walk(name, adjoint=False):
        kind, body = ops[name]
        if kind == "adjoint":
            return walk(body.split()[0], not adjoint)
        if kind == "compose":
            children = body.split(" : ", 1)[0].split(", ")
            if not adjoint:
                children.reverse()
            return [row for child in children for row in walk(child, adjoint)]
        code = {
            "multiply": 1,
            "fft": 2,
            "pad": 3,
            "mix": 4,
            "real_part": 5,
            "joint": 6,
            "ramp": 7,
            "dual_ramp": 7,
            "grid": 8,
        }.get(kind, 0)
        attrs = re.search(r"\{([^}]*)\}", body)
        attrs = attrs[1] if attrs else ""
        if kind == "mix" and "over =" in attrs:
            code = 0
        flags = sum(
            bit
            for key, bit in (
                ("corner", 1),
                ("centered", 2),
                ("inverse", 4),
                ("packed = true", 8),
                ("wraps", 16),
            )
            if key in attrs
        )
        axes = ()
        if kind == "fft":
            axes = tuple(
                map(int, re.search(r"axes = array<i64: ([^>]+)>", attrs)[1].split(", "))
            )
        elif kind in ("ramp", "dual_ramp"):
            axes = (int(re.search(r"axis = (\d+)", attrs)[1]),)
        assert len(axes) <= 4
        return [[code, int(adjoint), flags, len(axes), *axes, *([0] * (4 - len(axes)))]]

    top = re.search(r"mri.apply (%op\d+),", text)[1]
    rows = walk(top)
    return [len(rows), *(word for row in rows for word in row)]


def query(lib, words):
    count = words[0]
    given = (ctypes.c_int64 * len(words))(*words)
    out = (ctypes.c_int32 * (2 + 2 * count))()
    if not lib.mrlang_cpu_rules(given, out):
        return None
    return _rules.Passes(
        _rules.STATES[out[0]],
        out[1],
        tuple((_rules.PARTS[out[2 + 2 * i]], out[3 + 2 * i]) for i in range(count)),
    )


def compare(op, lib):
    text, _ = form(op, even=True)
    words = mlir_words(text)
    assert _rules.describe(list(reversed(op._factors()))) == words
    assert _rules.passes(op) == query(lib, words)


def examples():
    spatial = (2, 4, 6)
    fine = (4, 6, 8)
    maps = torch.ones(3, *spatial, dtype=torch.complex64)
    coils = Coils(maps, spatial, storage=torch.bfloat16)
    made = Made(CoilKernels(maps[:, :2, :2, :2], spatial))
    fft = FFT(coils.oshape, (1, 2, 3))
    wide_fft = FFT(fine, (0, 1, 2))
    yield "center", wide_fft @ Pad(spatial, fine), True, True
    yield "wrap", wide_fft @ Pad(spatial, fine, wraps=True), False, False
    yield "pairs", fft @ coils, True, True
    # Lines describes an operator, not whether a made-map kernel was emitted.
    yield "made", fft @ made, True, False
    gridded = product(
        transform((3,), spatial, fine, [torch.ones(n) for n in spatial], 6)
    )
    yield "grid", gridded, False, True  # separate Gridded rule
    numbers, shear = torch.zeros(3, dtype=torch.float64), FFT(spatial, 2, centred=False)
    turn = shear.H @ Ramp(spatial, numbers, 2) @ shear
    yield "turn", turn, False, False  # for the general passes (compose.h)
    pair = (2, *spatial)
    shear = FFT(pair, 3, centred=False)
    dual = shear.H @ _DualRamp(pair, numbers, numbers, 3, True) @ shear
    yield "dual", dual, False, False
    yield "rank4", FFT((2, 4, 6, 8), (0, 1, 2, 3)), True, False
    yield "inverse", FFT(spatial, 1, inverse=True), True, True


def test_descriptors_against_mlir(native_rules):
    for name, op, lines, _ in examples():
        for directed in (op, op.H):
            compare(directed, native_rules)
            assert (_rules.passes(directed) is not None) == lines, name
    # Pad._emit chooses corner over wraps, if both were requested.
    p = Pad((2, 4), (4, 8), corner=True, wraps=True)
    compare(p, native_rules)
    assert _rules.describe([p])[3] == 1
    # The direct spelling is supported even outside a flattened _factors() list.
    for inverse in (False, True):
        for centered in (False, True):
            f = FFT((4, 6), 1, inverse=inverse, centred=centered)
            assert _rules.describe([f]) == mlir_words(form(f, even=True)[0])
    # Other operators must remain unknown to Lines even if they emit valid MLIR.
    shape = (2, 4, 6)
    matrix = Matrices(torch.ones(2, 3, 4), shape, axis=1, over=1)
    joint = Joint(torch.ones(3, 2, 4, 6), torch.ones(3, 4, 6), torch.ones(5, 4, 6))
    for op in (matrix, joint, RealPart(shape, 1), RealPairs(shape)):
        compare(op, native_rules)
        compare(op.H, native_rules)


def test_descriptor_limits(native_rules):
    # Three factors at default emission, not a centered FFT record.
    f = FFT((4, 5), (0, 1))
    assert mlir_words(form(f)[0])[0] == 3
    assert _rules.describe([f])[0] == 1
    assert _rules.passes(f) is None
    assert _rules.passes(f.H) is None
    # An uncentered transform is not subject to the odd-centering guard.
    compare(FFT((4, 5), (0, 1), centred=False), native_rules)
    # This fixed-width descriptor cannot express more than four FFT axes.
    f = FFT((2, 2, 2, 2, 2), (0, 1, 2, 3, 4))
    assert _rules.describe([f])[1] == 0
    assert _rules.passes(f) is None


def draw(seed):
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    rank = rng.randint(2, 4)
    shape = tuple(2 * rng.randint(1, 3) for _ in range(rank))
    factors = []
    for _ in range(rng.randint(1, 5)):
        kind = rng.randrange(7)
        axis = rng.randrange(rank)
        if kind == 0:
            axes = tuple(sorted(rng.sample(range(rank), rng.randint(1, rank))))
            op = FFT(
                shape,
                axes,
                inverse=rng.choice((False, True)),
                centred=rng.choice((False, True)),
            )
        elif kind == 1:
            dtype = rng.choice((torch.complex64, torch.float32))
            storage = rng.choice((None, torch.bfloat16))
            op = Diagonal(
                torch.randn(shape, dtype=dtype, generator=generator),
                shape,
                storage=storage,
            )
        elif kind == 2:
            wide = tuple(n + 2 * rng.randint(0, 1) for n in shape)
            op = Pad(
                shape,
                wide,
                corner=rng.choice((False, True)),
                wraps=rng.choice((False, True)),
            )
        elif kind == 3:
            n = shape[axis]
            packed = rng.choice((False, True))
            sizes = (n * (n + 1) // 2,) if packed else (rng.randint(2, 4), n)
            op = Mix(
                torch.randn(sizes, generator=generator), shape, axis=axis, packed=packed
            )
        elif kind == 4 and rank >= 3:
            op = Ramp(
                shape,
                torch.randn(3, dtype=torch.float64, generator=generator),
                max(rank - 3, axis),
            )
        elif kind == 5:
            op = RealPart(shape, rng.randint(0, shape[0]), torch.ones(shape[-1]))
        else:
            op = FFT(shape, axis)
        # Pad/Mix may be rectangular: only reverse after the current input
        # shape has been chosen, when the direction still fits the chain.
        if op.ishape == op.oshape and rng.choice((False, True)):
            op = op.H
        factors.insert(0, op)
        shape = op.oshape
    return _simplest(factors, simple=True)


@pytest.mark.parametrize("start", range(930100, 931100, 100))
def test_fresh_descriptors(native_rules, start):
    for seed in range(start, start + 100):
        op = draw(seed)
        compare(op, native_rules)
        back = op.H
        if all(isinstance(f, Identity) for f in back._factors()):
            # The algebra simplified this adjoint away; no MLIR to read.
            assert _rules.passes(back) is None
        else:
            compare(back, native_rules)


def test_structural_rules_are_not_kernel_admission(native_rules, tmp_path):
    opt = pathlib.Path(os.environ.get("MRLANG_OPT", ROOT / "build/compiler/mrlang-opt"))
    if not opt.is_file():
        pytest.skip("mri-emit-lines compiler is not built")
    for name, op, lines, emitted in examples():
        for direction, directed in (("forward", op), ("adjoint", op.H)):
            source = tmp_path / f"{name}-{direction}.mlir"
            unit = source.with_suffix(".cu")
            source.write_text(form(directed)[0])
            pipeline = f"builtin.module(func.func(mri-emit-lines{{output={unit}}}))"
            subprocess.run(
                [
                    str(opt),
                    str(source),
                    f"--pass-pipeline={pipeline}",
                    "-o",
                    os.devnull,
                ],
                check=True,
            )
            assert (_rules.passes(directed) is not None) == lines
            assert unit.exists() == emitted, (name, direction)
