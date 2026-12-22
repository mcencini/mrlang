"""Build the CPU non-uniform FFT modules: FINUFFT, linked statically into
one small library per instruction level (FINUFFT has no run-time dispatch of
its own, so each level is a separate build, chosen when mrlang loads).

    python tools/build_nufft.py [output directory]
    python tools/build_nufft.py --target windows-x86_64 [output directory]

Linux builds are native (GCC).  The macOS and Windows modules are built from
x86-64 Linux with zig (``pip install ziglang``) and the OpenMP header of
``libomp-18-dev``; their OpenMP calls bind to the runtime PyTorch ships there
(libomp, libiomp5md).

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


#: Targets built with zig from Linux, and what CMake calls their system.
CROSS = {"macos-arm64": ("Darwin", "arm64"), "windows-x86_64": ("Windows", "AMD64")}
NM = os.environ.get("LLVM_NM", "llvm-nm-18")


def fetch(src: pathlib.Path) -> None:
    if not (src / "CMakeLists.txt").is_file():
        src.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "-q", FINUFFT_URL, src])
    run(["git", "-C", src, "checkout", "-q", FINUFFT_COMMIT])


def ship_license(src: pathlib.Path, out: pathlib.Path) -> None:
    """The wheel carries the license of what it links statically."""
    shutil.copy(src / "LICENSE", out / "LICENSE.finufft.txt")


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


def openmp_import_library(objects: list[pathlib.Path], work: pathlib.Path) -> str:
    """An import library of libiomp5md.dll for the OpenMP calls in objects."""
    text = subprocess.run(
        [NM, "-u", *map(str, objects)], capture_output=True, text=True, check=True
    ).stdout
    names = sorted(
        {
            line.split()[-1]
            for line in text.splitlines()
            if line.split()
            and line.split()[-1].startswith(("__kmpc_", "omp_"))
            and line.split()[-1] != "__kmpc_dispatch_deinit"  # defined by us
        }
    )
    definition = work / "libiomp5md.def"
    definition.write_text(
        "LIBRARY libiomp5md.dll\nEXPORTS\n" + "".join(f"  {n}\n" for n in names)
    )
    lib = work / "libiomp5md.lib"
    run(
        [sys.executable, "-m", "ziglang", "dlltool", "-m", "i386:x86-64"]
        + ["-d", definition, "-l", lib]
    )
    return str(lib)


def cross(target: Target, out: pathlib.Path, work: pathlib.Path) -> None:
    system, processor = CROSS[target.name]
    work = work / target.name
    src = work.parent / "finufft"
    fetch(src)
    ship_license(src, out)
    tools = zig_wrappers(work / "bin", target)
    omp = f"-fopenmp -I{openmp_header(work)}"
    for level in target.levels:
        build = work / level
        arch = " ".join(_level_flags(level, zig=True))
        run(
            ["cmake", "-S", src, "-B", build, "-G", "Ninja"]
            + [
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_SYSTEM_NAME={system}",
                f"-DCMAKE_SYSTEM_PROCESSOR={processor}",
                f"-DCMAKE_C_COMPILER={tools['cc']}",
                f"-DCMAKE_CXX_COMPILER={tools['c++']}",
                f"-DCMAKE_AR={tools['ar']}",
                f"-DCMAKE_RANLIB={tools['ranlib']}",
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
                f"-DCPM_SOURCE_CACHE={work.parent / 'cpm'}",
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
        link = [tools["c++"], "-shared", "-s", obj, *libraries]
        if system == "Darwin":
            link += ["-Wl,-undefined,dynamic_lookup"]
        else:
            link += [
                openmp_import_library([obj, *libraries], work),
                f"-Wl,--out-implib={work / 'nufft.lib'}",
            ]
        run([*link, "-o", dst])
        print(f"{dst.name}: {dst.stat().st_size / 2**20:.1f} MiB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mrlang's NUFFT modules.")
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    parser.add_argument("--target", choices=sorted(TARGETS), default=host_target().name)
    args = parser.parse_args()
    target = TARGETS[args.target]
    out = args.out or ROOT / "src" / "mrlang" / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(os.environ.get("MRLANG_NUFFT_BUILD", ROOT / "build" / "nufft"))
    if target.name in CROSS:
        cross(target, out, work)
        return
    if target != host_target():
        sys.exit(f"the {target.name} modules are built on that platform")
    cc, cxx = os.environ.get("CC", "gcc"), os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    src = work / "finufft"
    fetch(src)
    ship_license(src, out)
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
