"""Storage and arithmetic types of mri.multiply at the linalg boundary."""

import os
import subprocess
from pathlib import Path

import pytest

OPT = os.environ.get(
    "MRLANG_OPT", Path(__file__).resolve().parents[2] / "build/compiler/mrlang-opt"
)
C = "complex<f32>"


def multiply(weights, elem, attrs, *flags, domain="4", codomain="4"):
    x, y = f"tensor<{domain}x{elem}>", f"tensor<{codomain}x{elem}>"
    w = f"tensor<{weights}>"
    op = f"!mri.linop<{x} -> {y}>"
    text = f"""func.func @product(%w: {w}, %x: {x}) -> {y} {{
  %m = mri.multiply %w {{{attrs}}} : {w} as {op}
  %y = mri.apply %m, %x : {op}, {x}
  return %y : {y}
}}
"""
    return subprocess.run([OPT, *flags], input=text, capture_output=True, text=True)


@pytest.mark.parametrize(
    "weights, elem, attrs, message",
    [
        ("4xi8", "i8", "", "floating-point real components"),
        ("4xcomplex<i32>", "complex<i32>", "", "floating-point real components"),
        ("4xcomplex<f32>", "complex<i32>", "", "floating-point real components"),
        ("4xi8", C, "", "cannot multiply"),
        ("4xbf16", "f16", "", "same width"),
        ("4xf16", "bf16", "", "same width"),
        ("4x2xbf16", "complex<f16>", "pairs", "same width"),
        ("4xcomplex<f16>", "complex<bf16>", "", "same width"),
        ("4x2xf16", "f32", "pairs", "needs complex data"),
        ("4x2xi8", C, "pairs", "in a real type"),
        ("4x2xcomplex<f32>", C, "pairs", "in a real type"),
        ("4x?xbf16", C, "pairs", "size two"),
        ("4x3xbf16", C, "pairs", "size two"),
        ("4x2xf16", C, "pairs, each", "second weight axis"),
    ],
)
def test_invalid_storage(weights, elem, attrs, message):
    # Reject in the dialect, even if lowering has not been requested.
    result = multiply(weights, elem, attrs)
    assert result.returncode > 0
    assert message in result.stderr, result.stderr


@pytest.mark.parametrize(
    "weights, elem, attrs, operation",
    [
        ("4xf16", "f32", "", "arith.extf"),
        ("4xbf16", C, "", "arith.shli"),
        ("4x2xbf16", C, "pairs", "arith.shli"),
        ("1x2xf16", C, "pairs", "arith.extf"),
        ("4x2xf64", C, "pairs", "arith.truncf"),
        ("4xcomplex<f64>", C, "", "arith.truncf"),
        ("4xcomplex<f32>", "complex<f64>", "", "arith.extf"),
        ("4xcomplex<f32>", C, "rounded", "arith.mulf"),
        ("4xf16", "f16", "", "arith.mulf"),
        ("4xbf16", "bf16", "", "arith.mulf"),
    ],
)
def test_storage_lowers(weights, elem, attrs, operation):
    result = multiply(weights, elem, attrs, "--mri-lower-to-linalg")
    assert result.returncode == 0, result.stderr
    assert "linalg.generic" in result.stdout and operation in result.stdout


def test_each_uses_logical_axes():
    result = multiply(
        "2x4x2xbf16", C, "pairs, each", "--mri-lower-to-linalg", codomain="2x4"
    )
    assert result.returncode == 0, result.stderr
    assert "tensor.extract" in result.stdout and "arith.shli" in result.stdout


@pytest.mark.parametrize(
    "weights, domain, codomain",
    [
        ("2x0x2xbf16", "0", "2x0"),
        ("2x3x2xbf16", "4", "2x4"),
        ("2x3x4x2xbf16", "4", "2x3x4"),
    ],
)
def test_invalid_each_extent(weights, domain, codomain):
    result = multiply(weights, C, "pairs, each", domain=domain, codomain=codomain)
    assert result.returncode > 0 and "second weight axis" in result.stderr


def test_static_groups_cover_the_full_row():
    result = multiply(
        "2x3x2xbf16",
        C,
        "pairs, each",
        "--mri-lower-to-linalg",
        domain="6",
        codomain="2x6",
    )
    assert result.returncode == 0, result.stderr
