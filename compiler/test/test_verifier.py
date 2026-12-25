# ruff: noqa: B023, E501, F821, UP038
"""The mri dialect rejects ill-formed operator descriptions with a clear error.

Run with pytest; needs mrlang-opt (MRLANG_OPT, or build/compiler/mrlang-opt).
"""

import os
import pathlib
import subprocess

import pytest

OPT = os.environ.get(
    "MRLANG_OPT", str(pathlib.Path(__file__).parents[2] / "build/compiler/mrlang-opt")
)
IMG, KSP = "tensor<16x16xcomplex<f32>>", "tensor<4x16x16xcomplex<f32>>"
LIN = lambda d, c: f"!mri.linop<{d} -> {c}>"  # noqa: E731


def run(body: str, args: str, *flags: str):
    text = f"func.func @f({args}) {{\n{body}\n  return\n}}\n"
    return subprocess.run([OPT, *flags], input=text, capture_output=True, text=True)


CASES = {
    "ramp along a leading axis": (
        "%n: tensor<5x3xf64>",
        f"""  %R = mri.ramp %n {{axis = 0, row = 0}} : tensor<5x3xf64> as {LIN("tensor<2x4x8x16xcomplex<f32>>", "tensor<2x4x8x16xcomplex<f32>>")}""",
        "needs one of the last three axes",
    ),
    "ramp of two numbers": (
        "%n: tensor<5x2xf64>",
        f"""  %R = mri.ramp %n {{axis = 0, row = 0}} : tensor<5x2xf64> as {LIN("tensor<4x8x16xcomplex<f32>>", "tensor<4x8x16xcomplex<f32>>")}""",
        "needs rows of three f64",
    ),
    "ramp without its row": (
        "%n: tensor<5x3xf64>",
        f"""  %R = mri.ramp %n {{axis = 0, row = 5}} : tensor<5x3xf64> as {LIN("tensor<4x8x16xcomplex<f32>>", "tensor<4x8x16xcomplex<f32>>")}""",
        "has no row 5",
    ),
    "fold with a table of floats": (
        "%t: tensor<2x8x1xf32>, %f: tensor<16x1xi32>, %p: tensor<16xcomplex<f32>>",
        f"""  %F = mri.fold %t, %f, %p {{axis = 0}} : tensor<2x8x1xf32>, tensor<16x1xi32>, tensor<16xcomplex<f32>> as {LIN(IMG, "tensor<8x16xcomplex<f32>>")}""",
        "the tables hold 32-bit integers",
    ),
    "fold past the last axis": (
        "%t: tensor<2x8x1xi32>, %f: tensor<16x1xi32>, %p: tensor<16xcomplex<f32>>",
        f"""  %F = mri.fold %t, %f, %p {{axis = 2}} : tensor<2x8x1xi32>, tensor<16x1xi32>, tensor<16xcomplex<f32>> as {LIN(IMG, "tensor<8x16xcomplex<f32>>")}""",
        "axis 2 is out of range",
    ),
    "compose with mismatched shapes": (
        f"%w: {KSP}, %v: tensor<4x16x8xcomplex<f32>>",
        f"""  %C = mri.multiply %w : {KSP} as {LIN(IMG, KSP)}
  %D = mri.multiply %v : tensor<4x16x8xcomplex<f32>> as {LIN("tensor<4x16x8xcomplex<f32>>", "tensor<4x16x8xcomplex<f32>>")}
  %A = mri.compose %D, %C : {LIN("tensor<4x16x8xcomplex<f32>>", "tensor<4x16x8xcomplex<f32>>")}, {LIN(IMG, KSP)}""",
        "factor 1 produces",
    ),
    "apply to a tensor outside the domain": (
        f"%w: {KSP}, %x: {KSP}",
        f"""  %C = mri.multiply %w : {KSP} as {LIN(IMG, KSP)}
  %y = mri.apply %C, %x : {LIN(IMG, KSP)}, {KSP}""",
        "is not in the operator's domain",
    ),
    "weights that do not broadcast": (
        "%w: tensor<5x16xcomplex<f32>>",
        f"  %C = mri.multiply %w : tensor<5x16xcomplex<f32>> as {LIN(IMG, KSP)}",
        "do not broadcast to the codomain",
    ),
    "codomain smaller than the domain": (
        f"%w: {IMG}",
        f"  %C = mri.multiply %w : {IMG} as {LIN(KSP, IMG)}",
        "codomain has fewer dimensions",
    ),
    "complex weights on real data": (
        f"%w: {IMG}",
        f"  %C = mri.multiply %w : {IMG} as {LIN('tensor<16x16xf32>', 'tensor<16x16xf32>')}",
        "cannot multiply data of element type",
    ),
    "fft axis out of range": (
        "",
        f"  %F = mri.fft {{axes = array<i64: 2>}} : {LIN(IMG, IMG)}",
        "axis 2 is out of range",
    ),
    "fft of real data": (
        "",
        f"  %F = mri.fft {{axes = array<i64: 0>}} : {LIN('tensor<16xf32>', 'tensor<16xf32>')}",
        "needs complex data",
    ),
    "fft that changes the type": (
        "",
        f"  %F = mri.fft {{axes = array<i64: 0>}} : {LIN(IMG, KSP)}",
        "domain and codomain must be the same type",
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_rejected(name):
    args, body, message = CASES[name]
    result = run(body, args)
    assert result.returncode != 0
    assert message in result.stderr


def test_algebra_canonicalizes():
    """adjoint(compose(M, F, C)) becomes compose(C^H, F^H, M^H); (A^H)^H is A."""
    body = f"""  %C = mri.multiply %w : {KSP} as {LIN(IMG, KSP)}
  %F = mri.fft {{axes = array<i64: 1, 2>, centered}} : {LIN(KSP, KSP)}
  %A = mri.compose %F, %C : {LIN(KSP, KSP)}, {LIN(IMG, KSP)}
  %AH = mri.adjoint %A : {LIN(IMG, KSP)}
  %AHH = mri.adjoint %AH : {LIN(KSP, IMG)}
  %N = mri.compose %AH, %AHH : {LIN(KSP, IMG)}, {LIN(IMG, KSP)}
  %y = mri.apply %N, %x : {LIN(IMG, IMG)}, {IMG}
  "test.use"(%y) : ({IMG}) -> ()"""
    result = run(
        body, f"%w: {KSP}, %x: {IMG}", "--canonicalize", "--allow-unregistered-dialect"
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    # N = (C^H F^H)(F C): one flat product of four factors, adjoints pushed
    # onto the leaves, no double adjoint left.
    assert out.count("mri.compose") == 1 and out.count("mri.adjoint") == 2
    compose = next(line for line in out.splitlines() if "mri.compose" in line)
    assert compose.split(":")[0].count("%") == 5
