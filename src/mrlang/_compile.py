"""Compiling operator forms to kernels.

This runs when the kernel libraries are built (``tools/build_kernels.py``,
at wheel-build time), not on the user's machine: a normal installation loads
finished libraries and contains no compiler.  The one exception is the
opt-in ``MRLANG_JIT=1``, which compiles a form the shipped catalog lacks.

The compiler is the ``mrlang-opt`` driver with ``mlir-translate`` and
``clang`` from LLVM 18 behind it.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

_ROOT = pathlib.Path(__file__).resolve().parents[2]
#: Bump when the pipelines below or the compiler change what they produce.
PIPELINE_VERSION = "9"


class CompileError(RuntimeError):
    """An operator form could not be compiled, or the compiler is not installed."""


def symbol(text: str, even: bool) -> str:
    """The name of the kernel for a form.  ``even``: compiled on the promise
    that centered FFTs only see even sizes (centering folded into passes)."""
    even = even and "centered" in text  # the promise only matters to centered FFTs
    key = f"{PIPELINE_VERSION}\0{int(even)}\0{text}".encode()
    return "mrlang_k_" + hashlib.sha256(key).hexdigest()[:20]


def tool(env: str, *candidates: str) -> str:
    names = [os.environ[env]] if env in os.environ else list(candidates)
    for name in names:
        found = shutil.which(name) or (name if pathlib.Path(name).is_file() else None)
        if found:
            return found
    raise CompileError(f"compiler tool {candidates[-1]!r} not found; set {env} or install LLVM 18")


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise CompileError(f"{pathlib.Path(cmd[0]).name} failed:\n{result.stderr.strip()}")


_FRONT = ["--linalg-fuse-elementwise-ops", "--mri-reuse-buffers", "--eliminate-empty-tensors",
          "--one-shot-bufferize", "--cse", "--canonicalize", "--buffer-deallocation-pipeline"]
# Each pass over the data is split over threads along its outermost
# dimension; the inner dimensions stay plain loops for the vectorizer.
_CPU = ["--mri-lower-to-runtime=backend=cpu", "--mri-copies-to-linalg", "--convert-linalg-to-parallel-loops", "--mri-parallelize-outer-loops",
        "--convert-scf-to-openmp", "--canonicalize", "--lower-affine", "--convert-complex-to-llvm",
        "--convert-scf-to-cf", "--convert-math-to-llvm", "--expand-strided-metadata", "--lower-affine",
        "--finalize-memref-to-llvm", "--convert-arith-to-llvm", "--convert-openmp-to-llvm",
        "--convert-func-to-llvm", "--convert-cf-to-llvm", "--reconcile-unrealized-casts"]
_CUDA = [
    ["--mri-copies-to-linalg", "--mri-reductions-innermost", "--convert-linalg-to-parallel-loops",
     "--mri-collapse-parallel-loops", "--mri-alloc-on-device", "--mri-lower-to-runtime=backend=cuda",
     "--scf-parallel-loop-tiling=parallel-loop-tile-sizes=256 no-min-max-bounds=true",
     "--gpu-map-parallel-loops", "--convert-parallel-loops-to-gpu", "--gpu-kernel-outlining"],
    ["--nvvm-attach-target=chip=sm_60 O=3", "--convert-complex-to-llvm", "--expand-strided-metadata",
     "--lower-affine", "--convert-scf-to-cf", "--convert-gpu-to-nvvm", "--convert-math-to-llvm",
     "--finalize-memref-to-llvm", "--convert-arith-to-llvm", "--convert-index-to-llvm", "--convert-func-to-llvm",
     "--convert-cf-to-llvm", "--gpu-to-llvm", "--reconcile-unrealized-casts",
     "--gpu-module-to-binary=format=assembly"],
]


def _object(text: str, even: bool, kind: str, work: pathlib.Path) -> pathlib.Path:
    """Compile one form (its function already carries its symbol name)."""
    opt = tool("MRLANG_OPT", str(_ROOT / "build" / "compiler" / "mrlang-opt"), "mrlang-opt")
    translate = tool("MLIR_TRANSLATE", "mlir-translate-18", "mlir-translate")
    clang = tool("CLANG", "clang-18", "clang")
    name = symbol(text, even)
    src = work / f"{name}.mlir"
    src.write_text(text.replace("@mrlang_kernel(", f"@{name}(", 1))
    lower = "--mri-lower-to-linalg" + ("=assume-even-fft-sizes" if even else "")
    stages = [["--canonicalize", lower] + _FRONT + (_CPU if kind == "cpu" else _CUDA[0])]
    if kind == "cuda":
        stages.append(_CUDA[1])
    for i, passes in enumerate(stages):
        dst = work / f"{name}.{i}.mlir"
        run([opt, str(src), *passes, "-o", str(dst)])
        src = dst
    ll = work / f"{name}.ll"
    run([translate, "--mlir-to-llvmir", str(src), "-o", str(ll)])
    # Parallel loops call the OpenMP runtime interface; point those calls at
    # the mrlang runtime's own implementation (see runtime/cpu/threads.cpp).
    code = ll.read_text().replace("@__kmpc_", "@mrlang_kmpc_")
    if kind == "cuda" and "@memcpy" in code:
        raise CompileError(f"{name}: host memcpy in code that handles device memory")
    if "@memrefCopy" in code:
        raise CompileError(f"{name}: a buffer copy was left to MLIR's runner library, which is not shipped")
    ll.write_text(code)
    flags = ["-O3", "-march=x86-64-v3"] if kind == "cpu" else ["-O2"]
    obj = work / f"{name}.o"
    run([clang, *flags, "-c", "-fPIC", "-Wno-override-module", str(work / f"{name}.ll"), "-o", str(obj)])
    return obj


def build_library(forms: list[tuple[str, bool]], kind: str, out: pathlib.Path) -> list[str]:
    """Compile forms into one kernel library; returns their symbols.

    The runtime's symbols stay undefined: the runtime library is loaded
    first, globally, and they bind to it.
    """
    clang = tool("CLANG", "clang-18", "clang")
    unique = {symbol(text, even): (text, even) for text, even in forms}.values()
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        objects = [str(_object(text, even, kind, work)) for text, even in unique]
        tmp_out = out.with_suffix(f".{os.getpid()}.tmp")
        run([clang, "-shared", *objects, "-o", str(tmp_out)])
        os.replace(tmp_out, out)
    return [symbol(text, even) for text, even in unique]


def build_runtime(kind: str, out: pathlib.Path) -> None:
    """Compile the runtime library for a device kind."""
    rt = _ROOT / "runtime"
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    if kind == "cpu":
        inc = [f"-I{rt}", f"-I{_ROOT / 'third_party' / 'pocketfft'}"]
        src = [str(p) for p in (rt / "cpu").glob("*.cpp")]
        zig = subprocess.run([sys.executable, "-m", "ziglang", "version"], capture_output=True).returncode == 0
        if zig:  # old-glibc target, C++ library linked statically
            run([sys.executable, "-m", "ziglang", "c++", "-target", "x86_64-linux-gnu.2.17", "-march=x86_64_v3",
                 "-O3", "-fPIC", "-std=c++17", "-shared", "-s", *inc, *src, "-o", str(tmp)])
        else:
            cxx = tool("CLANGXX", "clang++-18", "clang++")
            run([cxx, "-O3", "-march=x86-64-v3", "-fPIC", "-std=c++17", "-shared", "-static-libstdc++",
                 "-static-libgcc", *inc, *src, "-o", str(tmp)])
    else:
        clang = tool("CLANG", "clang-18", "clang")
        run([clang, "-O2", "-fPIC", "-shared", f"-I{rt}", *[str(p) for p in (rt / "cuda").glob("*.c")],
             "-l:libdl.so.2", "-o", str(tmp)])
    os.replace(tmp, out)
