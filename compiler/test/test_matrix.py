"""The register-blocked loops for a matrix along one axis (LowerMatrix.cpp)."""

import pathlib
import re
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))

from mrlang import _compile  # noqa: E402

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


def lowered(
    axis,
    weights,
    factor=False,
    packed=False,
    step="--mri-lower-matrix",
    over=0,
    mirrored=0,
):
    """The adjoint of the matrix, or the matrix behind a factor per sample."""
    how = f"{{axis = {axis} : i64{', packed = true' if packed else ''}"
    how += f", mirrored = {mirrored}" if mirrored else ""
    how += f", over = {over}}}" if over else "}"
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
    if over and packed:
        return done.stderr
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


@pytest.mark.parametrize("factor", [False, True])  # the adjoint, or behind a factor
@pytest.mark.parametrize(
    "axis, over, weights",
    [
        (1, 1, "tensor<?x?x?xcomplex<f32>>"),
        (1, 1, "tensor<?x?x?x?xcomplex<f32>>"),
    ],
)
def test_a_matrix_for_every_place_before_its_axis_too(axis, over, weights, factor):
    out = lowered(axis, weights, factor=factor, over=over)
    assert "vector<16xf32>" in out and out.count("linalg.generic") == 1


def test_matrices_along_the_last_axis_with_others_before_keep_plain_loops():
    out = lowered(2, "tensor<?x?x?xcomplex<f32>>", over=1)
    assert "vector<16xf32>" not in out and "linalg.generic" in out


def test_a_matrix_by_its_triangle_has_no_places_before_it():
    said = lowered(1, "tensor<?x?x?xcomplex<f32>>", packed=True, over=1)
    assert "error" in said and "over" in said


@pytest.mark.parametrize("lanes", [4, 8, 16])
def test_registers_are_as_wide_as_the_processor_has_them(lanes):
    step = f"--mri-lower-matrix=lanes={lanes}"
    out = lowered(1, "tensor<?x?x?xcomplex<f32>>", step=step)
    found = {int(n) for n in re.findall(r"vector<(\d+)xf32>", out)}
    assert found == {lanes}


def test_every_level_says_how_wide_its_registers_are():
    levels = {n for t in _compile.TARGETS.values() for n in t.levels}
    assert levels == set(_compile._LANES)


def test_parts_of_registers_are_read_by_one_function_where_there_are_no_masks():
    load = "<4 x float> @llvm.masked.load.v4f32.p0(ptr"
    code = f"""define void @f(ptr %p, <4 x i1> %m) {{
  %1 = call {load} %p, i32 4, <4 x i1> %m, <4 x float> zeroinitializer)
  ret void
}}
declare {load} nocapture, i32 immarg, <4 x i1>, <4 x float>) #1
attributes #1 = {{ nounwind }}
"""
    out = _compile._parts_once(code, _compile.host_target())
    assert out.count("llvm.masked.load") == 2  # declared, and in that function
    assert "%1 = call <4 x float> @mrlang_load_part_v4f32(ptr %p" in out
    assert "define linkonce_odr" in out and "noinline" in out


def test_a_factor_for_every_sample_goes_into_the_same_loops():
    out = lowered(1, "tensor<?x?xf32>", factor=True)
    assert "vector<16xf32>" in out
    assert out.count("linalg.generic") == 1


def test_a_hermitian_matrix_by_its_triangle_is_left_alone():
    out = lowered(0, "tensor<?x?x?xcomplex<f32>>", packed=True)
    assert "vector<16xf32>" not in out and "linalg.generic" in out


def test_a_mirrored_matrix_is_one_real_one():
    said = lowered(2, "tensor<?x?xf32>", factor=True, mirrored=3)
    assert "arith.subf" in said and said.count("scf.parallel") > 2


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
    back = lowered(2, "tensor<?x?xf32>", step=card)
    # A large matrix goes by tiles, which copy no more than they need.
    # Forward it has two sizes of tile; the adjoint's lies the way of strips already.
    for out, turned in ((ahead, 1), (back, 0)):
        assert out.count("memref.alloc(") == out.count("memref.dealloc") == turned
        assert out.count("scf.parallel") == 1 + turned
        assert out.count("gpu.launch ") == 1 + turned


@pytest.mark.parametrize("kept, products", [(4, 32), (8, 64)])
def test_a_thread_of_a_card_multiplies_in_shared_memory(kept, products):
    card = "--mri-lower-matrix=card=true"
    out = lowered(2, "tensor<?x?xf32>", factor=True, step=card)
    loops = [loop.split("scf.yield")[0] for loop in out.split("scf.for")[1:]]
    tile = next(loop for loop in loops if loop.count("arith.mulf") == products)
    # Four lines' data, and the entries in one read.
    assert tile.count("memref.load") == tile.count("workgroup") == 5
    assert tile.count("vector.extract") == 4 * (2 + kept)
    # Small matrices go by strips: four lines' data and four entries.
    strip = lowered(2, "tensor<?x?xf32>", step=card).split("scf.for")[-1]
    strip = strip.split("scf.yield")[0]
    assert strip.count("memref.load") == 8 and strip.count("arith.mulf") == 32
    # The place in a vector is no value: the kernel would get it as an argument, and
    # take each entry through its stack.
    assert "llvm.extractelement" not in out and "llvm.insertelement" not in out
