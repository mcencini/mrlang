"""The real share-places lowering: contiguous lanes, scalar strides and tails.

Execute the generated CPU LLVM code, serializing the independent parallel
iterations with SCF-to-CF for this host-only test. A non-unit (or unknown)
grid stride must never be treated as a contiguous raw LLVM vector access.
"""

import ctypes
import pathlib
import random
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).parents[2]
OPT = ROOT / "build" / "compiler" / "mrlang-opt"


def form(source_stride=1, output_stride=1, complex_data=False):
    elem = "complex<f32>" if complex_data else "f32"
    body = "%b = arith.addf %a0, %a0 : f32"
    if complex_data:
        body = """%re = complex.re %a0 : complex<f32>
      %im = complex.im %a0 : complex<f32>
      %r2 = arith.addf %re, %re : f32
      %i2 = arith.addf %im, %im : f32
      %b = complex.create %r2, %i2 : complex<f32>"""
    data = f"tensor<2x?x{elem}>"
    source = f"memref<2x?x{elem}, strided<[?, {source_stride}], offset: ?>>"
    output = f"memref<2x?x{elem}, strided<[?, {output_stride}], offset: ?>>"
    return f"""func.func @run(%a: {source}, %out: {output})
    attributes {{mri.places = 1 : i64}} {{
  %x = bufferization.to_tensor %a restrict : {source}
  %one = arith.constant 1 : index
  %n = memref.dim %a, %one : {source}
  %e = tensor.empty(%n) : {data}
  %y = linalg.generic {{indexing_maps = [affine_map<(i,j) -> (i,j)>,
                                         affine_map<(i,j) -> (i,j)>],
                        iterator_types = ["parallel", "parallel"]}}
    ins(%x : {data}) outs(%e : {data}) {{
    ^bb0(%a0: {elem}, %o: {elem}):
      {body}
      linalg.yield %b : {elem}
  }} -> {data}
  bufferization.materialize_in_destination %y in restrict writable %out
    : ({data}, {output}) -> ()
  return
}}
"""


def lower(text, lanes, *passes):
    return subprocess.run(
        [str(OPT), f"--mri-share-places=lanes={lanes}", *passes, "-"],
        input=text,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("stride", [2, "?"])
@pytest.mark.parametrize("side", ["read", "write"])
def test_vector_access_requires_proven_unit_grid_stride(stride, side):
    strides = (stride, 1) if side == "read" else (1, stride)
    done = lower(form(*strides), 4)
    assert done.returncode != 0
    assert f"a vector grid {side} without a statically unit stride" in done.stderr
    # The scalar lowering still uses proper strided memref reads and writes.
    scalar = lower(form(*strides), 1)
    assert scalar.returncode == 0, scalar.stderr
    assert "memref.load" in scalar.stdout and "memref.store" in scalar.stdout
    assert "llvm.load" not in scalar.stdout and "llvm.store" not in scalar.stdout


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("side", ["read", "write"])
def test_vector_guard_uses_the_collapsed_grid_stride(stride, side):
    # The final two axes constitute one contiguous *logical* grid. They are
    # collapsible with either element stride 1 or 2, but only 1 permits SIMD.
    source_stride, output_stride = (stride, 1) if side == "read" else (1, stride)

    def memref(step):
        return f"memref<2x3x4xf32, strided<[?, {4 * step}, {step}], offset: ?>>"

    source, output = memref(source_stride), memref(output_stride)
    data = "tensor<2x3x4xf32>"
    text = f"""func.func @run(%a: {source}, %out: {output})
    attributes {{mri.places = 2 : i64}} {{
  %x = bufferization.to_tensor %a restrict : {source}
  %e = tensor.empty() : {data}
  %y = linalg.generic {{indexing_maps = [affine_map<(i,j,k) -> (i,j,k)>,
                                         affine_map<(i,j,k) -> (i,j,k)>],
                        iterator_types = ["parallel", "parallel", "parallel"]}}
    ins(%x : {data}) outs(%e : {data}) {{
    ^bb0(%a0: f32, %o: f32):
      %b = arith.addf %a0, %a0 : f32
      linalg.yield %b : f32
  }} -> {data}
  bufferization.materialize_in_destination %y in restrict writable %out
    : ({data}, {output}) -> ()
  return
}}
"""
    done = lower(text, 4)
    if stride == 1:
        assert done.returncode == 0, done.stderr
        assert "memref.collapse_shape" in done.stdout
        assert "vector<4xf32>" in done.stdout
    else:
        assert done.returncode != 0
        assert f"a vector grid {side} without a statically unit stride" in done.stderr


@pytest.mark.parametrize("lanes", [0, -1])
def test_invalid_lane_width_is_rejected(lanes):
    done = lower(form(), lanes)
    assert done.returncode != 0
    assert "number of places per register must be positive" in done.stderr


def tool(name):
    found = shutil.which(f"{name}-18") or shutil.which(name)
    if not found:
        pytest.skip(f"needs {name}")
    return found


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    path = tmp_path_factory.mktemp("share_places")
    cached = {}

    def compile_one(lanes, inputs, outputs, complex_data):
        key = (lanes, inputs, outputs, complex_data)
        if key in cached:
            return cached[key]
        steps = [
            "--canonicalize",
            "--convert-complex-to-llvm",
            "--convert-scf-to-cf",
            "--convert-vector-to-llvm",
            "--expand-strided-metadata",
            "--finalize-memref-to-llvm",
            "--convert-arith-to-llvm",
            "--convert-func-to-llvm",
            "--convert-cf-to-llvm",
            "--reconcile-unrealized-casts",
        ]
        lowered = lower(form(inputs, outputs, complex_data), lanes, *steps)
        assert lowered.returncode == 0, lowered.stderr
        # Verify the fast path really remains a vector load and store (paired
        # real/imaginary lanes for complex numbers), not a scalar fallback.
        if lanes > 1:
            width = lanes * (2 if complex_data else 1)
            assert f"vector<{width}xf32>" in lowered.stdout
            assert "llvm.load" in lowered.stdout and "llvm.store" in lowered.stdout
        ll = path / f"k{len(cached)}.ll"
        obj, lib = ll.with_suffix(".o"), ll.with_suffix(".so")
        subprocess.run(
            [tool("mlir-translate"), "--mlir-to-llvmir", "-o", str(ll), "-"],
            input=lowered.stdout,
            text=True,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                tool("llc"),
                "-relocation-model=pic",
                "-filetype=obj",
                str(ll),
                "-o",
                str(obj),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [tool("cc"), "-shared", str(obj), "-o", str(lib)],
            check=True,
            capture_output=True,
        )
        kernel = ctypes.CDLL(str(lib)).run
        kernel.restype = None
        descriptor = [ctypes.c_void_p] * 2 + [ctypes.c_int64] * 5
        kernel.argtypes = descriptor * 2
        cached[key] = kernel
        return kernel

    return compile_one


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("lanes", [1, 4, 8, 16])
def test_padded_leading_stride_and_odd_tail(native, lanes, complex_data):
    run = native(lanes, 1, 1, complex_data)
    for count in (1, 3, 7, 17, 1023, 1024, 1025, 2051):
        compare(run, count, 1, 1, complex_data)


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("stride", [2, "?"])
def test_scalar_nonunit_read_and_write(native, stride, complex_data):
    run = native(1, stride, stride, complex_data)
    for count in (1, 9, 1027):
        compare(run, count, 2, 2, complex_data)


def compare(run, count, inputs, outputs, complex_data):
    """Use a fresh seed and sentinel-filled gaps to detect stray stores."""
    seed = random.SystemRandom().getrandbits(64)
    rng = random.Random(seed)
    width = 2 if complex_data else 1
    source_row, output_row = count * inputs + 5, count * outputs + 9
    source_offset, output_offset = 3, 7
    source_size = (source_offset + 2 * source_row) * width
    output_size = (output_offset + 2 * output_row) * width
    source = (ctypes.c_float * source_size)(
        *(rng.randint(-1000, 1000) for _ in range(source_size))
    )
    sentinel = -99999.0
    output = (ctypes.c_float * output_size)(*([sentinel] * output_size))
    expected = [sentinel] * output_size
    for row in range(2):
        for place in range(count):
            for component in range(width):
                i = (
                    width * (source_offset + row * source_row + place * inputs)
                    + component
                )
                j = (
                    width * (output_offset + row * output_row + place * outputs)
                    + component
                )
                expected[j] = 2.0 * source[i]
    run(
        ctypes.addressof(source),
        ctypes.addressof(source),
        source_offset,
        2,
        count,
        source_row,
        inputs,
        ctypes.addressof(output),
        ctypes.addressof(output),
        output_offset,
        2,
        count,
        output_row,
        outputs,
    )
    assert list(output) == expected, f"seed {seed}, count {count}"
