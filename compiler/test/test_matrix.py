"""The register-blocked loops for a matrix along one axis (LowerMatrix.cpp)."""

import pathlib
import subprocess

import pytest

OPT = pathlib.Path(__file__).parents[2] / "build" / "compiler" / "mrlang-opt"
STEPS = [
    "--canonicalize",
    "--mri-lower-to-linalg",
    "--linalg-fuse-elementwise-ops",
    "--mri-reuse-buffers",
    "--eliminate-empty-tensors",
    "--one-shot-bufferize",
    "--cse",
    "--canonicalize",
]
DATA = "tensor<?x?x?xcomplex<f32>>"


def lowered(axis, weights, factor=False, packed=False, step="--mri-lower-matrix"):
    """The adjoint of the matrix, or the matrix behind a factor per sample."""
    how = f"{{axis = {axis} : i64{', packed = true' if packed else ''}}}"
    linop = f"!mri.linop<{DATA} -> {DATA}>"
    given = {"x": DATA, "w": weights, "c": DATA}
    heads = ", ".join(f"%{n}_m: {kept(t)}" for n, t in given.items())
    reads = "\n".join(
        f"  %{n} = bufferization.to_tensor %{n}_m restrict : {kept(t)}"
        for n, t in given.items()
    )
    last = (
        f"%a = mri.compose %m, %d : {linop}, {linop}"
        if factor
        else f"%a = mri.adjoint %m : {linop}"
    )
    text = f"""func.func @f({heads}, %y_m: {kept(DATA)}) {{
{reads}
  %m = mri.mix %w {how} : {weights} as {linop}
  %d = mri.multiply %c : {DATA} as {linop}
  {last}
  %y = mri.apply %a, %x : {linop}, {DATA}
  bufferization.materialize_in_destination %y in restrict writable %y_m
    : ({DATA}, {kept(DATA)}) -> ()
  return
}}
"""
    done = subprocess.run(
        [str(OPT), *STEPS, step, "-"], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def kept(tensor):
    return tensor.replace("tensor", "memref")


@pytest.mark.parametrize(
    "axis, weights",
    [
        (0, "tensor<?x?xf32>"),
        (1, "tensor<?x?xcomplex<f32>>"),
        (2, "tensor<?x?xf32>"),
        (1, "tensor<?x?x?xcomplex<f32>>"),
    ],
)
def test_a_matrix_along_an_axis_keeps_its_sums_in_registers(axis, weights):
    out = lowered(axis, weights)
    assert "vector<16xf32>" in out and "scf.parallel" in out
    assert out.count("linalg.generic") == 1  # for axes shorter than a register


def test_a_factor_for_every_sample_goes_into_the_same_loops():
    out = lowered(1, "tensor<?x?xf32>", factor=True)
    assert "vector<16xf32>" in out
    assert out.count("linalg.generic") == 1


def test_a_hermitian_matrix_by_its_triangle_is_left_alone():
    out = lowered(0, "tensor<?x?x?xcomplex<f32>>", packed=True)
    assert "vector<16xf32>" not in out and "linalg.generic" in out


def test_a_thread_of_a_card_keeps_several_sums():
    card = "--mri-lower-matrix=card=true sums=4 coils=2"
    out = lowered(1, "tensor<?x?x?xcomplex<f32>>", step=card)
    # Two coils' data and four entries a term, sixteen numbers kept.
    loop = out[out.index("scf.for") :]
    assert loop[: loop.index("scf.yield")].count("memref.load") == 6
    assert "linalg.generic" not in out and "vector" not in out


def test_a_matrix_along_the_last_axis_is_turned_once_for_a_card():
    card = "--mri-lower-matrix=card=true"
    ahead = lowered(2, "tensor<?x?xf32>", factor=True, step=card)
    assert ahead.count("memref.alloc") == ahead.count("scf.parallel") - 1 == 1
    back = lowered(2, "tensor<?x?xf32>", step=card)  # lies that way already
    assert "memref.alloc" not in back and back.count("scf.parallel") == 1
