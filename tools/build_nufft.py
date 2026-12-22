"""Build the CPU non-uniform FFT modules: FINUFFT, linked statically into
one small library per instruction level (FINUFFT has no run-time dispatch of
its own, so each level is a separate build, chosen when mrlang loads).

    python tools/build_nufft.py [output directory]
    python tools/build_nufft.py --target windows-x86_64 [output directory]

Linux and Windows builds are native: GCC, and on Windows the clang of MSYS2's
CLANG64 environment.  The macOS module is built from x86-64 Linux with zig
(``pip install ziglang``) and the OpenMP header of ``libomp-18-dev``.  On
Windows and macOS OpenMP binds to the runtime PyTorch ships (libiomp5md,
libomp), through a stub naming the entry points it exports
(runtime/compat/libiomp5md.def); this is bartorch's arrangement
(cmake/openmp.cmake).

FINUFFT is fetched at the commit bartorch ships, built with DUCC0 as its FFT
(no FFTW, which is GPL) and with OpenMP, but linked without an OpenMP
runtime: the calls bind to the runtime PyTorch already has in the process, so
both share one thread pool.

With NVCC set to NVIDIA's compiler, cuFINUFFT is built too, into
nufft_cuda.so.  That is the one step of mrlang that needs the CUDA toolkit,
and only where the module is built: device code is emitted as portable PTX
(compute_60), which the driver compiles for the card on first use, the CUDA
runtime is linked statically, and cuFFT is the one PyTorch ships.  The
shipped module was built with conda-forge's cuda-nvcc 12.4, cuda-cudart-static
and libcufft-dev, and GCC 12.

Needs cmake, ninja, git and a GCC.  For a library that runs on old Linux
distributions, point CC and CXX at a toolchain with an old glibc sysroot
(conda-forge's gcc_linux-64 with sysroot_linux-64=2.17 is what the shipped
modules are built with).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mrlang._compile import (  # noqa: E402
    TARGETS,
    Target,
    _level_flags,
    host_target,
)

FINUFFT_URL = "https://github.com/flatironinstitute/finufft.git"
FINUFFT_COMMIT = "b3584138f9795c30bec5510f0c177deeb5aca7ee"  # the commit bartorch pins


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


#: The OpenMP entry points of the runtime PyTorch ships on Windows and macOS.
OMP_DEF = ROOT / "runtime" / "compat" / "libiomp5md.def"


def fetch(src: pathlib.Path) -> None:
    if not (src / "CMakeLists.txt").is_file():
        src.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "-q", FINUFFT_URL, src])
    run(["git", "-C", src, "checkout", "-q", FINUFFT_COMMIT])


def ship_licenses(src: pathlib.Path, cpm: pathlib.Path, out: pathlib.Path) -> None:
    """The wheel carries the notices of what it links statically: FINUFFT's and
    those of the dependencies CMake fetched for it."""
    shutil.copy(src / "LICENSE", out / "LICENSE.finufft.txt")
    if (src / "NOTICE").is_file():
        shutil.copy(src / "NOTICE", out / "LICENSE.finufft.NOTICE.txt")
    for path in cpm.glob("*/*/LICENSE*"):
        shutil.copy(path, out / f"LICENSE.{path.parts[-3]}.{path.name}")


def zig_wrappers(work: pathlib.Path, target: Target) -> dict[str, pathlib.Path]:
    """One executable per tool, as CMake wants them."""
    work.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, args in (
        ("cc", f"cc -target {target.zig}"),
        ("c++", f"c++ -target {target.zig}"),
        ("ar", "ar"),
        ("ranlib", "ranlib"),
    ):
        path = work / f"zig-{name}"
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m ziglang {args} "$@"\n')
        path.chmod(0o755)
        out[name] = path
    return out


def openmp_header(work: pathlib.Path) -> pathlib.Path:
    """A directory holding only omp.h, so that no other host header is seen."""
    header = os.environ.get("OMP_HEADER") or next(
        map(str, pathlib.Path("/usr/lib/llvm-18").rglob("omp.h")), None
    )
    if not header:
        sys.exit("omp.h not found: install libomp-18-dev or set OMP_HEADER")
    inc = work / "omp"
    inc.mkdir(parents=True, exist_ok=True)
    shutil.copy(header, inc / "omp.h")
    return inc


def openmp_stub(target: Target, work: pathlib.Path) -> pathlib.Path:
    """What to link against in place of an OpenMP runtime: an import library of
    libiomp5md.dll on Windows, a text stub of torch's libomp.dylib on macOS.
    A call the list lacks is a link error, not a second runtime."""
    work.mkdir(parents=True, exist_ok=True)
    if target.name == "windows-x86_64":
        lib = work / "libiomp5md.dll.a"
        run(
            [os.environ.get("DLLTOOL", "llvm-dlltool"), "-m", "i386:x86-64"]
            + ["-d", OMP_DEF, "-l", lib, "-D", "libiomp5md.dll"]
        )
        return lib
    names = [
        line.strip()
        for line in OMP_DEF.read_text().splitlines()
        if line.startswith((" ", "\t")) and line.strip()
    ]
    symbols = ", ".join(f"_{name}" for name in names)
    stub = work / "libomp.tbd"
    stub.write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ arm64-macos ]\n"
        "install-name: '@rpath/libomp.dylib'\n"
        "current-version: 5.0.0\n"
        "compatibility-version: 5.0.0\n"
        "exports:\n"
        "  - targets: [ arm64-macos ]\n"
        f"    symbols: [ {symbols} ]\n"
        "...\n"
    )
    return stub


def foreign(target: Target, out: pathlib.Path, work: pathlib.Path) -> None:
    """The modules that bind to PyTorch's LLVM or Intel OpenMP runtime."""
    work = work / target.name
    src = work.parent / "finufft"
    cpm = work.parent / "cpm"
    fetch(src)
    if target.name == "macos-arm64":  # from x86-64 Linux, with zig
        tools = zig_wrappers(work / "bin", target)
        omp = f"-fopenmp -I{openmp_header(work).as_posix()}"
        system = ["-DCMAKE_SYSTEM_NAME=Darwin", "-DCMAKE_SYSTEM_PROCESSOR=arm64"]
        # Where torch keeps its libomp, seen from mrlang/_kernels.
        link_flags = ["-Wl,-rpath,@loader_path/../../torch/lib"]
    else:  # natively, with MSYS2's clang
        if target != host_target():
            sys.exit(f"the {target.name} modules are built on that platform")
        names = {"cc": "clang", "c++": "clang++", "ar": "llvm-ar"}
        names["ranlib"] = "llvm-ranlib"
        tools = {k: pathlib.Path(shutil.which(v) or v) for k, v in names.items()}
        omp = "-fopenmp"
        system = []
        # The C++ runtime goes inside: the wheel brings no DLL besides ours.
        link_flags = ["-static"]
    stub = openmp_stub(target, work)
    for level in target.levels:
        build = work / level
        arch = " ".join(_level_flags(level, zig=target.name == "macos-arm64"))
        run(
            ["cmake", "-S", src, "-B", build, "-G", "Ninja", *system]
            + [
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_C_COMPILER={tools['cc'].as_posix()}",
                f"-DCMAKE_CXX_COMPILER={tools['c++'].as_posix()}",
                f"-DCMAKE_AR={tools['ar'].as_posix()}",
                f"-DCMAKE_RANLIB={tools['ranlib'].as_posix()}",
                "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY",
                f"-DOpenMP_C_FLAGS={omp}",
                f"-DOpenMP_CXX_FLAGS={omp}",
                "-DOpenMP_C_LIB_NAMES=",
                "-DOpenMP_CXX_LIB_NAMES=",
                "-DFINUFFT_USE_DUCC0=ON",
                "-DFINUFFT_STATIC_LINKING=ON",
                "-DFINUFFT_USE_OPENMP=ON",
                f"-DFINUFFT_ARCH_FLAGS={arch}",
                "-DFINUFFT_ENABLE_INSTALL=OFF",
                f"-DCPM_SOURCE_CACHE={cpm.as_posix()}",
            ],
            stdout=subprocess.DEVNULL,
        )
        run(
            ["cmake", "--build", build, "--target", "finufft"],
            stdout=subprocess.DEVNULL,
        )
        libraries = [
            next(build.glob(f"**/lib{name}.a"))
            for name in ("finufft", "finufft_common", "ducc0")
        ]
        obj = build / "mrlang_nufft.o"
        compile_flags = ["-O2", "-std=c++17", "-fvisibility=hidden", *arch.split()]
        compile_flags.append("-DMRLANG_FOREIGN_OPENMP")
        run(
            [tools["c++"], *compile_flags, f"-I{src / 'include'}"]
            + ["-c", ROOT / "runtime" / "cpu" / "nufft.cpp", "-o", obj]
        )
        dst = out / f"nufft_cpu_{level}{target.suffix}"
        run(
            [tools["c++"], "-shared", "-s", *link_flags, obj, *libraries, stub]
            + ["-o", dst]
        )
        print(f"{dst.name}: {dst.stat().st_size / 2**20:.1f} MiB")
    ship_licenses(src, cpm, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mrlang's NUFFT modules.")
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    parser.add_argument("--target", choices=sorted(TARGETS), default=host_target().name)
    args = parser.parse_args()
    target = TARGETS[args.target]
    out = args.out or ROOT / "src" / "mrlang" / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(os.environ.get("MRLANG_NUFFT_BUILD", ROOT / "build" / "nufft"))
    if target.name in ("macos-arm64", "windows-x86_64"):
        foreign(target, out, work)
        return
    if target != host_target():
        sys.exit(f"the {target.name} modules are built on that platform")
    cc, cxx = os.environ.get("CC", "gcc"), os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    src = work / "finufft"
    fetch(src)
    for level in target.levels:
        build = work / level
        run(
            [
                "cmake",
                "-S",
                src,
                "-B",
                build,
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_C_COMPILER={cc}",
                f"-DCMAKE_CXX_COMPILER={cxx}",
                "-DFINUFFT_USE_DUCC0=ON",
                "-DFINUFFT_STATIC_LINKING=ON",
                "-DFINUFFT_USE_OPENMP=ON",
                f"-DFINUFFT_ARCH_FLAGS={' '.join(_level_flags(level))}",
                "-DFINUFFT_ENABLE_INSTALL=OFF",
                f"-DCPM_SOURCE_CACHE={work / 'cpm'}",
            ],
            stdout=subprocess.DEVNULL,
        )
        run(["cmake", "--build", build], stdout=subprocess.DEVNULL)
        dst = out / f"nufft_cpu_{level}.so"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        run(
            [
                cxx,
                "-O2",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-fvisibility=hidden",
                *_level_flags(level),
                f"-I{src / 'include'}",
                ROOT / "runtime" / "cpu" / "nufft.cpp",
                build / "src" / "libfinufft.a",
                build / "src" / "common" / "libfinufft_common.a",
                build / "src" / "libducc0.a",
                "-static-libstdc++",
                "-static-libgcc",
                "-Wl,--exclude-libs,ALL",
                "-Wl,-z,undefs",
                "-lpthread",
                "-lm",
                "-o",
                tmp,
            ]
        )
        run([strip, "--strip-unneeded", tmp])
        os.replace(tmp, dst)
        print(f"{dst.name}: {dst.stat().st_size / 2**20:.1f} MiB")
    ship_licenses(src, work / "cpm", out)
    nvcc = os.environ.get("NVCC") if target.name == "linux-x86_64" else None
    if nvcc:
        toolkit = pathlib.Path(
            os.environ.get(
                "CUDA_INCLUDE_ROOT", pathlib.Path(nvcc).resolve().parent.parent
            )
        )
        include = next(
            p
            for p in (
                toolkit / "targets" / "x86_64-linux" / "include",
                toolkit / "include",
            )
            if (p / "cufft.h").is_file()
        )
        cudart = next(toolkit.glob("**/libcudart_static.a"))
        build = work / "cuda"
        # runtime/cuda/nufft_sense.cu replaces cuFINUFFT's deconvolution pass
        # by one that also applies the coil maps; it reads the plan's private
        # members, so it is named a friend there.  The only change to FINUFFT.
        header = src / "include" / "cufinufft" / "cufinufft_plan_t.hpp"
        text = header.read_text()
        friend = "  friend struct mrlang_sense;\n"
        anchor = "  template<typename> friend struct cufinufft_gpu_data;\n"
        if friend not in text:
            if anchor not in text:
                sys.exit(
                    "cufinufft_plan_t.hpp is not as expected: cannot add the friend"
                )
            header.write_text(text.replace(anchor, anchor + friend))
        run(
            [
                "cmake",
                "-S",
                src,
                "-B",
                build,
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_C_COMPILER={cc}",
                f"-DCMAKE_CXX_COMPILER={cxx}",
                f"-DCMAKE_CUDA_COMPILER={nvcc}",
                f"-DCMAKE_CUDA_HOST_COMPILER={cxx}",
                "-DFINUFFT_USE_CPU=OFF",
                "-DFINUFFT_USE_CUDA=ON",
                "-DFINUFFT_STATIC_LINKING=ON",
                "-DFINUFFT_USE_OPENMP=OFF",
                "-DFINUFFT_ARCH_FLAGS=-march=x86-64",
                "-DFINUFFT_ENABLE_INSTALL=OFF",
                "-DCMAKE_CUDA_ARCHITECTURES=60-virtual",
                f"-DCPM_SOURCE_CACHE={work / 'cpm'}",
            ],
            stdout=subprocess.DEVNULL,
        )
        run(["cmake", "--build", build], stdout=subprocess.DEVNULL)
        # The fused pass, compiled exactly as cuFINUFFT's own execute.cu.
        import json
        import shlex

        entry = next(
            e
            for e in json.loads((build / "compile_commands.json").read_text())
            if e["file"].endswith("src/cuda/execute.cu")
        )
        sense = ROOT / "runtime" / "cuda" / "nufft_sense.cu"
        sense_obj = build / "mrlang_nufft_sense.o"
        cmd = shlex.split(entry["command"])
        cmd[cmd.index("-o") + 1] = str(sense_obj)
        cmd = [str(sense) if c == entry["file"] else c for c in cmd]
        if "-MF" in cmd:
            cmd[cmd.index("-MF") + 1] = str(sense_obj) + ".d"
        if "-MT" in cmd:
            cmd[cmd.index("-MT") + 1] = str(sense_obj)
        subprocess.run(cmd, check=True, cwd=entry["directory"])
        dst = out / "nufft_cuda.so"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        run(
            [
                cxx,
                "-O2",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-fvisibility=hidden",
                f"-I{src / 'include'}",
                f"-I{include}",
                ROOT / "runtime" / "cuda" / "nufft.cpp",
                sense_obj,
                build / "libcufinufft.a",
                build / "src" / "common" / "libfinufft_common.a",
                cudart,
                "-static-libstdc++",
                "-static-libgcc",
                "-Wl,--exclude-libs,ALL",
                "-Wl,-z,undefs",
                "-Wl,--gc-sections",
                "-lpthread",
                "-lm",
                "-ldl",
                "-lrt",
                "-o",
                tmp,
            ]
        )
        run([strip, "--strip-unneeded", tmp])
        os.replace(tmp, dst)
        print(f"{dst.name}: {dst.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
