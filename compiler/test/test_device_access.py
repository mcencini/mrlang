"""What a card's plain kernels are made of: complex numbers read and written
by one instruction, products joined to the sums they go into."""

import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).parents[2]
OPT = ROOT / "build" / "compiler" / "mrlang-opt"

KERNEL = """
gpu.module @m {
  llvm.func @k(%x: !llvm.ptr, %y: !llvm.ptr, %i: i64)
      attributes {gpu.kernel, nvvm.kernel} {
    %one = llvm.mlir.constant(1 : i32) : i32
    %own = llvm.alloca %one x !llvm.struct<(f32, f32)> : (i32) -> !llvm.ptr
    %from = llvm.getelementptr %x[%i]
      : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, f32)>
    %a = llvm.load %from : !llvm.ptr -> !llvm.struct<(f32, f32)>
    llvm.store %a, %own : !llvm.struct<(f32, f32)>, !llvm.ptr
    %b = llvm.load %own : !llvm.ptr -> !llvm.struct<(f32, f32)>
    llvm.store %b, %y : !llvm.struct<(f32, f32)>, !llvm.ptr
    llvm.return
  }
}
"""


def test_only_the_cards_memory_is_read_in_pairs():
    """The kernel's own stack slots are not aligned for it."""
    done = subprocess.run(
        [str(OPT), "--mri-paired-accesses", "-"],
        input=KERNEL,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    paired = re.findall(
        r"llvm\.(load|store) .*alignment = 8.*vector<2xf32>", done.stdout
    )
    assert paired == ["load", "store"]
    assert (
        len(re.findall(r"llvm\.(?:load|store) .*struct<\(f32, f32\)>", done.stdout))
        == 2
    )


@pytest.fixture(scope="module")
def ptx(tmp_path_factory):
    """The text of the kernels of ``A^H M A``, multiplied by coil maps."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
    try:
        import build_kernels
        from mrlang import _compile
    except ImportError as missing:
        pytest.skip(str(missing))
    text = next(
        t
        for t, even in build_kernels.both_parities(build_kernels.catalog())
        if even and t.count("mri.fft") >= 2 and "mri.multiply" in t and "bf16" not in t
    )
    kept = {}

    def keep(code):
        for m in _compile._IMAGE.finditer(code):
            raw = m.group(3).encode("latin-1")
            kept[len(kept)] = _compile._ESCAPE.sub(
                lambda e: bytes([int(e.group(1), 16)]), raw
            ).decode()
        return code

    patch = pytest.MonkeyPatch()
    patch.setattr(_compile, "_deflate_images", keep)
    try:
        _compile._ir(text, True, "cuda", tmp_path_factory.mktemp("ptx"))
    finally:
        patch.undo()
    return "\n".join(kept.values())


def test_complex_numbers_move_whole(ptx):
    assert "ld.global.v2.f32" in ptx and "st.global.v2.f32" in ptx
    assert "st.global.f32" not in ptx


def test_products_join_their_sums(ptx):
    """``.rn`` on a product or a sum forbids the driver's compiler to."""
    assert "fma.rn.f32" in ptx
    assert not re.search(r"\b(mul|add|sub)\.rn\.f32", ptx)


def test_a_card_reads_the_numbers_of_a_shift_itself():
    """They lie in its memory: read by the caller, the process ended there."""
    sys.path[:0] = [str(ROOT / "src")]
    import torch
    from mrlang import _compile
    from mrlang._apply import form
    from mrlang._linop import FFT, Ramp

    shape = (4, 6, 8)
    F = FFT(shape, axes=(1,), centred=False)
    A = F.H @ Ramp(shape, torch.zeros(3, dtype=torch.float64), 1) @ F
    text, _ = form(A, device=torch.device("cuda"), dtype=torch.complex64)
    passes = ["--canonicalize", "--mri-lower-to-linalg"]
    passes += [*_compile._FRONT, *_compile._CUDA[0]]
    done = subprocess.run(
        [OPT, "-", *passes], input=text, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    host, card = done.stdout.split("gpu.module", 1)
    assert "memref.load" in card and "memref.load" not in host


def test_a_block_may_have_any_number_of_threads(ptx):
    """The place of a thread is its block times the block's own size."""
    kernels = ptx.count(".visible .entry")
    assert kernels
    assert len(re.findall(r"%ctaid\.x", ptx)) == kernels
    assert len(re.findall(r"%ntid\.x", ptx)) == kernels


@pytest.mark.parametrize("how, kernels", [("", 4), ("tiles=1", 5)])
def test_a_matrix_along_the_last_axis_stays_in_registers(how, kernels, tmp_path):
    """A thread that keeps its matrix entries on a stack takes four times as long."""
    sys.path[:0] = [str(ROOT / "src")]
    import torch
    from mrlang import _compile
    from mrlang._apply import form
    from mrlang._linop import Mix

    A = Mix(torch.ones(5, 7), (3, 7), axis=1)
    patch = pytest.MonkeyPatch()
    first = [
        f"{p} {how}" if p.startswith("--mri-lower-matrix") else p
        for p in _compile._CUDA[0]
    ]
    patch.setattr(_compile, "_CUDA", [first, _compile._CUDA[1]])
    patch.setattr(_compile, "_deflate_images", lambda code: code)
    try:
        text, _ = form(A, device=torch.device("cuda"), dtype=torch.complex64)
        code = _compile._ir(text, True, "cuda", tmp_path).read_text()
    finally:
        patch.undo()
    # Two kernels a way, as the matrix is turned or packed first, and one with tiles.
    assert code.count(".visible .entry") == kernels and "__local_depot" not in code
