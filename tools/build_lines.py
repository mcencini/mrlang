# ruff: noqa: B023, E402, E501, F821, UP038
"""Build lines_cuda.so: the catalog's forms the compiler can write as fused
line-transform kernels (mrlang-opt --mri-emit-lines, runtime/cuda/lines).

    NVCC=... CXX=... python tools/build_lines.py [out]

The two halves can run on different machines, as the wheels are built: the
compiler where LLVM 18 is, nvcc where the oldest glibc is.

    python tools/build_lines.py --emit DIR          # the kernels' CUDA C++
    python tools/build_lines.py --units DIR [out]   # compiled into the library

Needs the compiler (build/compiler/mrlang-opt) and nvcc, nothing else: the
transform inside the kernels is mrlang's own (runtime/cuda/lines/transform.h)
and reads its length at run time.  A kernel carries the symbol of the form
it stands for, and the arguments of the generated kernel of that form, so at
run time it is taken in its place (mrlang._runtime.kernel).  The code is
shipped as PTX for any card (compute_60), as the other kernels are.
"""

from __future__ import annotations

import argparse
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


def emitted(work: pathlib.Path, only: str = "", names=()) -> list[pathlib.Path]:
    """The CUDA C++ of every catalog form the pass takes (with `only`: of
    those whose text has it; with `names`: of those symbols)."""
    opt = tool("MRLANG_OPT", str(ROOT / "build" / "compiler" / "mrlang-opt"))
    units = []
    seen = set()
    for text, even in build_kernels.both_parities(build_kernels.catalog()):
        # The pass decides which forms it takes.  A form with a centred
        # transform is taken in its even spelling (the lengths the kernels
        # transform are even); one without is the same for either parity.
        # Every kernel goes under the even form's symbol.
        if not even or text in seen or "mri.fft" not in text or only not in text:
            continue
        seen.add(text)
        name = symbol(text, True)
        if names and name not in names:
            continue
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


def host(out: pathlib.Path, given: pathlib.Path | None) -> None:
    """lines_cpu_<level>.so: the zero-filled forms with the host as the
    target of the same generated code (lines.cuh under
    MRLANG_LINES_LIBRARY: panels of lines, the CPU library's transform,
    the runtime's threads).  They bind to runtime_cpu_<level>.so when
    loaded, as the plain kernels do."""
    from toolchain import TARGETS, _level_flags, host_target

    target = host_target()
    assert target == TARGETS[target.name]
    cxx = os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    lines = ROOT / "runtime" / "cuda" / "lines"
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        units = sorted(given.glob("*.cu")) if given else emitted(work, "corner")
        if not units:
            sys.exit("no kernels to compile")
        units.append(lines / "support.cu")
        for level in target.levels:
            flags = ["-O3", "-std=c++17", "-fPIC", "-DMRLANG_LINES_LIBRARY"]
            flags += ["-ffp-contract=fast", "-fno-math-errno", "-Wno-psabi"]
            flags += ["-I", str(lines), *_level_flags(level)]

            def compile_(unit: pathlib.Path, flags=flags, level=level) -> pathlib.Path:
                obj = work / f"{unit.stem}.{level}.o"
                run = [cxx, *flags, "-x", "c++", "-c", str(unit), "-o", str(obj)]
                subprocess.run(run, check=True)
                return obj

            with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
                objs = list(pool.map(compile_, units))
            dst = out / f"lines_cpu_{level}{target.suffix}"
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            link = [*build_modules.LINK, "-lm"]
            subprocess.run([cxx, *map(str, objs), *link, "-o", str(tmp)], check=True)
            subprocess.run([strip, "--strip-unneeded", str(tmp)], check=True)
            os.replace(tmp, dst)
            size = dst.stat().st_size / 2**10
            print(f"{dst.name}: {len(units) - 1} kernels, {size:.0f} KiB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build lines_cuda.so.")
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--emit", type=pathlib.Path, help="only write the kernels")
    stage.add_argument("--units", type=pathlib.Path, help="compile written kernels")
    parser.add_argument(
        "--host",
        action="store_true",
        help="the CPU libraries (lines_cpu_<level>.so) in place of the card's",
    )
    parser.add_argument(
        "--dx",
        type=int,
        help="for comparison on a card, not shipped: cuFFTDx as the transform, "
        "at this one length (lines_dx<length>_cuda.so; zero-filled forms only)",
    )
    parser.add_argument("--symbols", default="", help="only these kernels (commas)")
    args = parser.parse_args()
    if args.emit:
        args.emit.mkdir(parents=True, exist_ok=True)
        print(f"{len(emitted(args.emit.resolve()))} kernels written to {args.emit}")
        return
    out = args.out or ROOT / "src" / "mrlang" / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    if args.host:
        host(out, args.units)
        return
    nvcc = os.environ.get("NVCC", "nvcc")
    cxx = os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    toolkit = pathlib.Path(nvcc).resolve().parent.parent
    cudart = next(toolkit.glob("**/libcudart_static.a"))
    lines = ROOT / "runtime" / "cuda" / "lines"
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        only = "corner" if args.dx else ""
        units = (
            sorted(args.units.glob("*.cu"))
            if args.units
            else emitted(work, only, set(filter(None, args.symbols.split(","))))
        )
        if not units:
            sys.exit("no kernels to compile")
        units.append(lines / "support.cu")
        flags = ["-O3", "-std=c++17", "-ccbin", cxx, "-Xcompiler", "-fPIC"]
        flags += ["-I", str(lines)]
        if args.dx:
            # cuFFTDx is compiled for a card's architecture, not as PTX.
            import importlib.util

            spec = importlib.util.find_spec("nvidia")
            mathdx = next(
                pathlib.Path(r) / "mathdx"
                for r in (spec.submodule_search_locations if spec else [])
                if (pathlib.Path(r) / "mathdx" / "include" / "cufftdx.hpp").exists()
            )
            cutlass = mathdx / "external" / "cutlass" / "include"
            flags += [f"-DMRLANG_LINES_DX={args.dx}", "-I", str(mathdx / "include")]
            flags += ["-I", str(cutlass)]
            for a in os.environ.get("MRLANG_LINES_ARCHS", "86 89").split():
                flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        else:
            flags += ["-gencode", "arch=compute_60,code=compute_60"]

        def compile_(unit: pathlib.Path) -> pathlib.Path:
            obj = work / (unit.stem + ".o")
            subprocess.run([nvcc, *flags, "-c", str(unit), "-o", str(obj)], check=True)
            return obj

        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            objs = list(pool.map(compile_, units))
        dst = out / (f"lines_dx{args.dx}_cuda.so" if args.dx else "lines_cuda.so")
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        link = [*build_modules.LINK, "-lpthread", "-ldl", "-lrt"]
        subprocess.run(
            [cxx, *map(str, objs), str(cudart), *link, "-o", str(tmp)], check=True
        )
        subprocess.run([strip, "--strip-unneeded", str(tmp)], check=True)
        os.replace(tmp, dst)
        size = dst.stat().st_size / 2**20
        print(f"{dst.name}: {len(units) - 1} kernels, {size:.1f} MiB")


if __name__ == "__main__":
    main()
