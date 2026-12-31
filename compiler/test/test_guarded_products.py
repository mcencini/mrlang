"""Run final CPU products at both ends of a page in an isolated process."""

import ctypes
import mmap
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import test_masked_certificate as masked
import test_vector_certificate as vector
import torch
from mrlang import _runtime

CLANG = shutil.which("clang-18") or shutil.which("clang")


def protect(address, mode):
    result = ctypes.CDLL(None, use_errno=True).mprotect(
        ctypes.c_void_p(address), ctypes.c_size_t(mmap.PAGESIZE), mode
    )
    if result:
        raise OSError(ctypes.get_errno(), "mprotect")


def guarded(stack, tensor, right, readonly):
    page = mmap.PAGESIZE
    n = tensor.nbytes
    assert 0 < n <= page
    block = stack.enter_context(mmap.mmap(-1, page * 3))
    start = ctypes.addressof(ctypes.c_char.from_buffer(block))
    protect(start, 0)
    protect(start + 2 * page, 0)
    where = start + page + (page - n if right else 0)
    ctypes.memmove(where, tensor.data_ptr(), n)
    if readonly:
        protect(start + page, mmap.PROT_READ)
    return (where, where, 0, *tensor.shape, *tensor.stride())


def run(path, fmt, rows, cols):
    import contextlib

    _runtime.runtime("cpu")
    fn = ctypes.CDLL(str(path)).product
    fn.restype = None
    fn.argtypes = [
        arg
        for rank in (3, 2, 2)
        for arg in ([ctypes.c_void_p] * 2 + [ctypes.c_int64] * (2 * rank + 1))
    ]
    g = torch.Generator().manual_seed(975)
    w = torch.randn(rows, cols, 2, generator=g).to(
        torch.bfloat16 if fmt == "bf16" else torch.float16
    )
    x = torch.randn(rows, cols, generator=g, dtype=torch.complex64)
    expected = torch.view_as_complex(w.double()) * x.cdouble()
    for workers in (1, 4):
        torch.set_num_threads(workers)
        for right in (False, True):
            with contextlib.ExitStack() as stack:
                a = guarded(stack, w, right, True)
                b = guarded(stack, x, right, True)
                y = torch.full_like(x, complex(float("nan"), float("nan")))
                result = guarded(stack, y, right, False)
                fn(*a, *b, *result)
                ctypes.memmove(y.data_ptr(), result[1], y.nbytes)
                torch.testing.assert_close(y.cdouble(), expected, rtol=3e-7, atol=2e-7)


def test_native_products(tmp_path):
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or not CLANG
        or not vector.parallel.OPT.is_file()
        or not vector.TRANSLATE
        or not vector.LLVM_OPT
        or not _runtime._file("runtime", "cpu").is_file()
    ):
        pytest.skip("needs Linux x86-64, CPU runtime and LLVM 18")
    avx512 = torch.backends.cpu.get_cpu_capability().upper() == "AVX512"
    cases = []
    for _, fmt, rows in vector.CASES:
        for cols in range(32, 36):
            case = vector.product(fmt, rows, cols)
            for style in ("native", "vector", "masked"):
                if style == "masked" and (cols == 32 or not avx512):
                    continue
                if style == "native":
                    text = vector.translate(case)[0]
                else:
                    text = (masked.masked if style == "masked" else vector.vectorize)(
                        case
                    )
                module = tmp_path / f"{fmt}-{cols}-{style}.so"
                subprocess.run(
                    [
                        CLANG,
                        "-shared",
                        "-fPIC",
                        "-O3",
                        "-march=native",
                        "-x",
                        "ir",
                        "-",
                        "-o",
                        str(module),
                    ],
                    input=text.replace("@__kmpc_", "@mrlang_kmpc_"),
                    text=True,
                    capture_output=True,
                    check=True,
                )
                cases.append(f"{module},{fmt},{rows},{cols}")
    subprocess.run(
        [sys.executable, __file__, *cases],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        library, kind, m, n = arg.split(",")
        print(Path(library).name, flush=True)
        run(library, kind, int(m), int(n))
