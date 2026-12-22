# ruff: noqa: B023, E402, E501, F821, UP038
"""Build lines_cuda.so: the catalog's forms the compiler can write as fused
line-transform kernels (mrlang-opt --mri-emit-lines, runtime/cuda/lines),
each compiled for a list of transform lengths.

    NVCC=... CXX=... python tools/build_lines.py [out]

Needs the compiler (build/compiler/mrlang-opt), nvcc, and the headers of
``pip install nvidia-mathdx``.  A kernel carries the symbol of the form it
stands for, and the arguments of the generated kernel of that form, so at
run time it is taken in its place when the lengths are ones it was compiled
for (mrlang._runtime.kernel).

MRLANG_LINES_SIZES lists the lengths, MRLANG_LINES_ARCHS the cards'
architectures.
"""

from __future__ import annotations

import concurrent.futures
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import build_kernels
import build_modules
from mrlang._compile import symbol, tool

SIZES = "64 128 192 256 384"


def emitted(work: pathlib.Path) -> list[pathlib.Path]:
    """The CUDA C++ of every catalog form the pass takes."""
    opt = tool("MRLANG_OPT", str(ROOT / "build" / "compiler" / "mrlang-opt"))
    units = []
    seen = set()
    for text, _ in build_kernels.both_parities(build_kernels.catalog()):
        # These forms have no centred transform, so the parity of the sizes
        # changes nothing: one kernel, under the even form's symbol.
        if "{corner}" not in text or text in seen:
            continue
        seen.add(text)
        name = symbol(text, True)
        src = work / f"{name}.mlir"
        unit = work / f"{name}.cu"
        src.write_text(text.replace("@mrlang_kernel(", f"@{name}(", 1))
        pipeline = f"builtin.module(func.func(mri-emit-lines{{output={unit}}}))"
        subprocess.run(
            [opt, str(src), f"--pass-pipeline={pipeline}", "-o", os.devnull], check=True
        )
        if unit.exists():
            units.append(unit)
    return units


def main() -> None:
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    out = out or ROOT / "src" / "mrlang" / "_kernels"
    nvcc = os.environ.get("NVCC", "nvcc")
    cxx = os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    import site

    roots = [*site.getsitepackages(), site.getusersitepackages()]
    mathdx = next(
        (
            pathlib.Path(r) / "nvidia" / "mathdx"
            for r in roots
            if (
                pathlib.Path(r) / "nvidia" / "mathdx" / "include" / "cufftdx.hpp"
            ).exists()
        ),
        None,
    )
    if mathdx is None:
        raise SystemExit("lines_cuda.so needs the headers of nvidia-mathdx")
    toolkit = pathlib.Path(nvcc).resolve().parent.parent
    cudart = next(toolkit.glob("**/libcudart_static.a"))
    lines = ROOT / "runtime" / "cuda" / "lines"
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        sizes = os.environ.get("MRLANG_LINES_SIZES", SIZES).split()
        (work / "lines_sizes.h").write_text(
            "#define MRLANG_LINES_SIZES(X) " + " ".join(f"X({n})" for n in sizes) + "\n"
        )
        units = emitted(work) + [lines / "support.cu"]
        flags = ["-O3", "-std=c++17", "-ccbin", cxx, "-Xcompiler", "-fPIC"]
        for a in os.environ.get("MRLANG_LINES_ARCHS", "86").split():
            flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        for d in (
            lines,
            work,
            mathdx / "include",
            mathdx / "external" / "cutlass" / "include",
        ):
            flags += ["-I", str(d)]

        def compile_(unit: pathlib.Path) -> pathlib.Path:
            obj = work / (unit.stem + ".o")
            subprocess.run([nvcc, *flags, "-c", str(unit), "-o", str(obj)], check=True)
            return obj

        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            objs = list(pool.map(compile_, units))
        dst = out / "lines_cuda.so"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                cxx,
                *map(str, objs),
                str(cudart),
                *build_modules.LINK,
                "-lpthread",
                "-ldl",
                "-lrt",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        subprocess.run([strip, "--strip-unneeded", str(tmp)], check=True)
        os.replace(tmp, dst)
        print(
            f"lines_cuda.so: {len(units) - 1} kernels x {len(sizes)} lengths, {dst.stat().st_size / 2**20:.1f} MiB"
        )


if __name__ == "__main__":
    main()
