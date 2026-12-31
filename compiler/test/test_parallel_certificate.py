"""Reproduce the Lean access certificates from actual CPU parallel MLIR.

Run this file as a script to print the module. Compiler CI compares its
output with the checked-in module, which formal CI checks with Lean.
"""

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mrlang import _compile  # noqa: E402

OPT = Path(os.environ.get("MRLANG_OPT", ROOT / "build/compiler/mrlang-opt"))
CHECKED = ROOT / "verification/MriVerification/ParallelProducts.lean"
WIDTH = {"bf16": 2, "f16": 2, "f32": 4, "complex<f32>": 8, "complex<f64>": 16}
CASES = (
    ("pairBF16", "2x3x2xbf16", "2x3", "2x3", "pairs"),
    ("pairFP16", "1x7x2xf16", "5x7", "5x7", "pairs"),
    ("perCoil", "4x11x2xbf16", "11", "4x11", "pairs, each"),
    ("broadcast", "1x3xf32", "5x3", "5x3", ""),
    ("volume", "3x5x7xcomplex<f32>", "3x5x7", "3x5x7", ""),
)


def lower(weights, domain, codomain, attrs, *, final=False):
    types = (weights, f"{domain}xcomplex<f32>", f"{codomain}xcomplex<f32>")
    w, x, y = (f"tensor<{t}>" for t in types)
    op = f"!mri.linop<{x} -> {y}>"
    a, b, c = (f"memref<{t}>" for t in types)
    text = f"""func.func @product(%w_m: {a}, %x_m: {b}, %y_m: {c}) {{
  %w = bufferization.to_tensor %w_m restrict : {a}
  %x = bufferization.to_tensor %x_m restrict : {b}
  %m = mri.multiply %w {{{attrs}}} : {w} as {op}
  %y = mri.apply %m, %x : {op}, {x}
  bufferization.materialize_in_destination %y in restrict writable %y_m
    : ({y}, {c}) -> ()
  return
}}
"""
    stop = (
        None if final else _compile._CPU.index("--convert-linalg-to-parallel-loops") + 1
    )
    flags = ["--canonicalize", "--mri-lower-to-linalg", "--mri-share-places"]
    result = subprocess.run(
        [OPT, *flags, *_compile._FRONT, *_compile._CPU[:stop]],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout, types


def site(arg, spec, indices):
    """Static identity memref, zero offset and a distinct allocation per argument."""
    shape, elem = re.fullmatch(r"((?:\d+x)+)(.+)", spec).groups()
    dims = list(map(int, shape[:-1].split("x")))
    axes = ", ".join(f"({n},{math.prod(dims[i+1:])})" for i, n in enumerate(dims))
    width = WIDTH[elem]
    capacity = width * math.prod(dims)
    args = ", ".join(indices)
    return f"⟨⟨{arg}, 0, {width}, [{axes}]⟩, {capacity}, [{args}]⟩"


def extract(text, types):
    """Consume the whole printed module. Unknown operations must fail closed."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    args = ", ".join(f"%arg{i}: memref<{t}>" for i, t in enumerate(types))
    if lines[:2] != ["module {", f"func.func @product({args}) {{"] or lines[-5:] != [
        "scf.reduce",
        "}",
        "return",
        "}",
        "}",
    ]:
        raise ValueError("unexpected module or argument layout")

    constants = {}
    indices = {}
    loads, stores = [], []
    dims = None
    for line in lines[2:-5]:
        if dims is None:
            m = re.fullmatch(r"(%\w+) = arith\.constant (\d+) : (index|i32)", line)
            if m:
                if m[3] == "index":
                    constants[m[1]] = int(m[2])
                    indices[m[1]] = f".lit {m[2]}"
                continue
            m = re.fullmatch(
                r"scf\.parallel \(([^)]+)\) = \(([^)]+)\) to "
                r"\(([^)]+)\) step \(([^)]+)\) \{",
                line,
            )
            if not m:
                raise ValueError(f"unexpected prelude: {line}")
            ivs = m[1].split(", ")
            lo, dims, step = (
                [constants[x] for x in part.split(", ")] for part in m.groups()[1:]
            )
            if lo != [0] * len(ivs) or step != [1] * len(ivs) or len(dims) != len(ivs):
                raise ValueError("unsupported loop bounds")
            indices.update((var, f".iv {i}") for i, var in enumerate(ivs))
            continue
        if re.fullmatch(
            r"%\w+ = (?:complex\.(?:re|im|create)"
            r"|arith\.(?:bitcast|extui|extf|shli|mulf|addf|subf)) [%\w ,:<>]+",
            line,
        ):
            continue
        m = re.fullmatch(
            r"(%\w+ = memref\.load|memref\.store %\w+,) %arg(\d+)"
            r"\[([^]]+)\] : memref<(.+)>",
            line,
        )
        if not m or types[int(m[2])] != m[4]:
            raise ValueError(f"unsupported operation: {line}")
        store = m[1].startswith("memref.store")
        if store != (m[2] == "2"):
            raise ValueError("unexpected access mode")
        access = site(m[2], m[4], [indices[x] for x in m[3].split(", ")])
        (stores if store else loads).append(access)
    if dims is None or len(stores) != 1 or not loads:
        raise ValueError("expected one parallel product")
    reads = ",\n    ".join(loads)
    return f"⟨{dims},\n   [{reads}],\n   {stores[0]}⟩"


def certificates():
    yield """-- Generated by compiler/test/test_parallel_certificate.py
import MriVerification.ParallelAccess

namespace MriVerification.ParallelProducts
open ParallelAccess
"""
    for name, *case in CASES:
        text, types = lower(*case)
        yield f"def {name} : Loop :=\n  {extract(text, types)}"
        yield f"example : accepts {name} := by decide\n"
    # Change index operands in emitted IR. These variants only reach the checker.
    text, types = lower(*CASES[0][1:])
    lane = text.replace(", %c1] : memref<2x3x2xbf16>", ", %c2] : memref<2x3x2xbf16>")
    race = re.sub(r"%arg2\[%\w+, ", "%arg2[%c0, ", text)
    short = text.replace("to (%c2, %c3)", "to (%c1, %c3)")
    for name, changed in (
        ("badLane", lane),
        ("sharedRow", race),
        ("missingRow", short),
    ):
        yield f"def {name} : Loop :=\n  {extract(changed, types)}"
        yield f"example : ¬ accepts {name} := by decide\n"
    yield """-- Redirect the output to the input's storage and shorten an allocation.
example : ¬ accepts { pairBF16 with store :=
  { pairBF16.store with view := { pairBF16.store.view with storage := 1 } } } := by
  decide
example : ¬ accepts { pairBF16 with store :=
  { pairBF16.store with capacity := pairBF16.store.capacity - 1 } } := by decide

end MriVerification.ParallelProducts"""


@pytest.mark.skipif(not OPT.is_file(), reason="needs mrlang-opt")
def test_compiler_access_certificates():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


@pytest.mark.skipif(not OPT.is_file(), reason="needs mrlang-opt")
def test_reject_unaccounted_access():
    text, types = lower(*CASES[0][1:])
    for op in ("memref.copy %arg1, %arg2", "func.call @opaque() : () -> ()"):
        with pytest.raises(ValueError, match="unsupported operation"):
            extract(text.replace("scf.reduce", op + "\nscf.reduce"), types)


if __name__ == "__main__":
    print("\n".join(certificates()))
