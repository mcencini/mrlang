"""Build the CPU non-uniform FFT modules: FINUFFT, linked statically into
one small library per instruction level (FINUFFT has no run-time dispatch of
its own, so each level is a separate build, chosen when mrlang loads).

    python tools/build_nufft.py [output directory]

FINUFFT is fetched at the commit bartorch ships, built on its DUCC0 path (no
FFTW, which is GPL) with the transforms themselves handed to the mrlang runtime
(runtime/cpu/finufft_fft.h), and with OpenMP, but linked without an OpenMP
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

import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mrlang._compile import CPU_LEVELS  # noqa: E402

FINUFFT_URL = "https://github.com/flatironinstitute/finufft.git"
FINUFFT_COMMIT = "b3584138f9795c30bec5510f0c177deeb5aca7ee"  # the commit bartorch pins


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def share_fft(src: pathlib.Path) -> None:
    """Send FINUFFT's transforms to the runtime: its ducc0::c2c calls become
    those of runtime/cpu/finufft_fft.h.  The only change to its CPU code."""
    path = src / "src" / "fft.cpp"
    text = path.read_text()
    include = '#include "ducc0/fft/fftnd_impl.h"\n'
    ours = f'#include "{ROOT / "runtime" / "cpu" / "finufft_fft.h"}"\n'
    if include not in text or text.count("ducc0::c2c(") != 18:
        sys.exit("finufft/src/fft.cpp is not as expected: cannot share the FFT")
    text = text.replace(include, ours).replace("ducc0::c2c(", "mrlang_fft::c2c(")
    path.write_text(text)


def main() -> None:
    out = (
        pathlib.Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "src" / "mrlang" / "_kernels"
    )
    work = pathlib.Path(os.environ.get("MRLANG_NUFFT_BUILD", ROOT / "build" / "nufft"))
    cc, cxx = os.environ.get("CC", "gcc"), os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    src = work / "finufft"
    if not (src / "CMakeLists.txt").is_file():
        work.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "-q", FINUFFT_URL, src])
    run(["git", "-C", src, "checkout", "-q", "-f", FINUFFT_COMMIT])
    share_fft(src)
    ducc = None
    for level in CPU_LEVELS:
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
                f"-DFINUFFT_ARCH_FLAGS=-march={level}",
                "-DFINUFFT_ENABLE_INSTALL=OFF",
                f"-DCPM_SOURCE_CACHE={work / 'cpm'}",
            ],
            stdout=subprocess.DEVNULL,
        )
        run(["cmake", "--build", build], stdout=subprocess.DEVNULL)
        ducc = ducc or next((work / "cpm").glob("ducc0/*/src"))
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
                f"-march={level}",
                f"-I{src / 'include'}",
                f"-I{ducc}",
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
    nvcc = os.environ.get("NVCC")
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
