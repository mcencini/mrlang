"""Leading-axis slabs through the developer driver and its verifier."""

import os
import subprocess
from pathlib import Path

import pytest

OPT = Path(
    os.environ.get(
        "MRLANG_OPT", Path(__file__).parents[2] / "build/compiler/mrlang-opt"
    )
)
pytestmark = pytest.mark.skipif(not OPT.is_file(), reason="needs mrlang-opt")

# A transform that mixes the leading axis on either side cannot be sliced.
PROGRAM = """
!i = !mri.linop<tensor<3x4xcomplex<f32>> -> tensor<3x4xcomplex<f32>>>
!a = !mri.linop<tensor<3x4xcomplex<f32>> -> tensor<5x3x4xcomplex<f32>>>
!f = !mri.linop<tensor<5x3x4xcomplex<f32>> -> tensor<5x3x4xcomplex<f32>>>
!b = !mri.linop<tensor<5x3x4xcomplex<f32>> -> tensor<3x4xcomplex<f32>>>
func.func @product() -> !i {
  %p = mri.opaque 0 {mri.restrict = array<i64: 2, 0, -1, -1, 2>} as !i
  %a = mri.opaque 1 {mri.restrict = array<i64: 1, 0, 1, -1, 0>} as !a
  %f = mri.opaque 2 {mri.restrict = array<i64: 2, 0, -1, 1, 2>} as !f
  %b = mri.opaque 3 {mri.restrict = array<i64: 1, 1, -1, 0, 0>} as !b
  %q = mri.opaque 4 {mri.restrict = array<i64: 2, 1, -1, -1, 2>} as !i
  %r = mri.compose %q, %b, %f, %a, %p : !i, !b, !f, !a, !i
  return %r : !i
}
"""


def run(text, valid=True):
    done = subprocess.run(
        [OPT, "--mri-simplify-products=slabs=true", "--verify-each", "-"],
        input=text,
        capture_output=True,
        text=True,
    )
    if valid:
        assert done.returncode == 0, done.stderr
    else:
        assert done.returncode != 0 and "slab" in done.stderr, done.stderr
    return done.stdout


def test_hoist_and_round_trip():
    text = run(PROGRAM)
    assert text.count("mri.each") == 1
    assert "mri.each %3, %2, %1" in text
    assert "repeat, slab = array<i64: 5, 0, 3>, sum" in text
    assert "mri.compose %4, %5, %0" in text
    assert run(text) == text


@pytest.mark.parametrize(
    "old,new",
    [
        ("5, 0, 3>", "4, 0, 3>"),
        ("5, 0, 3>", "5, 1, 4>"),
        ("5, 0, 3>", "5, 0>"),
        ("repeat, slab", "slab"),
        ("2, 0, -1, 1, 2>", "2, 0, -1, -1, 2>"),
    ],
)
def test_bad_loop(old, new):
    text = run(PROGRAM)
    assert old in text
    run(text.replace(old, new), valid=False)


@pytest.mark.parametrize(
    "text",
    [
        PROGRAM.replace("5x", "1x"),
        PROGRAM.replace("5x", "?x"),
        PROGRAM.replace("mri.restrict", "undeclared"),
        PROGRAM.replace("2, 0, -1, 1, 2", "2, 0, -1, 9, 2"),
    ],
)
def test_no_extent_based_guess(text):
    assert "mri.each" not in run(text)
