"""The rules for products (NormalRules.cpp) on MLIR's text."""

import pathlib
import subprocess

import pytest

OPT = pathlib.Path(__file__).parents[2] / "build" / "compiler" / "mrlang-opt"
IMAGE = "tensor<?x?xcomplex<f32>>"
COILS = "tensor<?x?x?xcomplex<f32>>"

HEAD = f"""
!image = !mri.linop<{IMAGE} -> {IMAGE}>
!coils = !mri.linop<{COILS} -> {COILS}>
!maps = !mri.linop<{IMAGE} -> {COILS}>
"""


def simplified(body, given="", normal=False):
    text = f"{HEAD}\nfunc.func @f(%x: {IMAGE}{given}) -> {IMAGE} {{\n{body}\n}}\n"
    how = f"--mri-simplify-products=normal={str(normal).lower()}"
    done = subprocess.run(
        [str(OPT), how, "-"], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


END = f"  %y = mri.apply %a, %x : !image, {IMAGE}\n  return %y : {IMAGE}"


def test_a_transform_and_its_adjoint_cancel_and_the_coils_leave_their_energy():
    out = simplified(
        f"""  %c = mri.multiply %w : {COILS} as !maps
  %f = mri.fft {{axes = array<i64: 1, 2>, centered}} : !coils
  %e = mri.compose %f, %c : !coils, !maps
  %h = mri.adjoint %e : !maps
  %a = mri.compose %h, %e : !mri.linop<{COILS} -> {IMAGE}>, !maps
{END}""",
        f", %w: {COILS}",
    )
    assert "mri.fft" not in out and "mri.compose" not in out
    assert out.count("mri.energy") == out.count("mri.multiply") == 1


@pytest.mark.parametrize("normal", [False, True])
def test_a_mask_and_a_basis_are_one_matrix_in_a_normal_operator_alone(normal):
    out = simplified(
        f"""  %b = mri.mix %w {{axis = 0 : i64}} : tensor<?x?xf32> as !image
  %m = mri.multiply %k : tensor<?x?xf32> as !image
  %e = mri.compose %m, %b : !image, !image
  %h = mri.adjoint %e : !image
  %a = mri.compose %h, %e : !image, !image
{END}""",
        ", %w: tensor<?x?xf32>, %k: tensor<?x?xf32>",
        normal,
    )
    assert ("mri.gram" in out) == normal
    assert ("packed = true" in out) == normal


def test_a_real_number_goes_to_the_front_and_a_complex_one_waits():
    body = """  %i = mri.scale 0.0, 1.0 as !image
  %two = mri.scale 2.0, 0.0 as !image
  %j = mri.opaque 7 as !image
  %a = mri.compose %j, %i, %j, %two, %j : !image, !image, !image, !image, !image
"""
    out = simplified(body + END)
    names = {}
    for line in out.splitlines():
        name, _, what = line.strip().partition(" = ")
        if what.startswith("mri.scale"):
            names[name] = "i" if "0.000000e+00, 1.0" in what else "2"
        elif what.startswith("mri.opaque"):
            names[name] = "j"
        elif what.startswith("mri.compose"):
            order = what.split(" : ")[0].removeprefix("mri.compose ").split(", ")
    assert [names[n] for n in order] == ["2", "j", "i", "j", "j"]


@pytest.mark.parametrize("known", ["isometry", "coisometry"])
def test_an_adjoint_cancels_on_the_side_that_is_known(known):
    out = simplified(
        f"""  %j = mri.opaque 7 {{{known}}} as !image
  %h = mri.adjoint %j : !image
  %a = mri.compose %h, %j : !image, !image
{END}"""
    )
    assert ("mri.opaque" in out) == (known == "coisometry")
