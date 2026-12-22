"""Build the CPU non-uniform FFT modules: FINUFFT, linked statically into
one small library per instruction level (FINUFFT has no run-time dispatch of
its own, so each level is a separate build, chosen when mrlang loads).

    python tools/build_nufft.py [output directory]

FINUFFT is fetched at the commit bartorch ships, built with DUCC0 as its FFT
(no FFTW, which is GPL) and with OpenMP, but linked without an OpenMP
runtime: the calls bind to the runtime PyTorch already has in the process, so
both share one thread pool.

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


def main() -> None:
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "src" / "mrlang" / "_kernels"
    work = pathlib.Path(os.environ.get("MRLANG_NUFFT_BUILD", ROOT / "build" / "nufft"))
    cc, cxx = os.environ.get("CC", "gcc"), os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    src = work / "finufft"
    if not (src / "CMakeLists.txt").is_file():
        work.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "-q", FINUFFT_URL, src])
    run(["git", "-C", src, "checkout", "-q", FINUFFT_COMMIT])
    for level in CPU_LEVELS:
        build = work / level
        run(["cmake", "-S", src, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
             f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}", "-DFINUFFT_USE_DUCC0=ON",
             "-DFINUFFT_STATIC_LINKING=ON", "-DFINUFFT_USE_OPENMP=ON", f"-DFINUFFT_ARCH_FLAGS=-march={level}",
             "-DFINUFFT_ENABLE_INSTALL=OFF", f"-DCPM_SOURCE_CACHE={work / 'cpm'}"], stdout=subprocess.DEVNULL)
        run(["cmake", "--build", build], stdout=subprocess.DEVNULL)
        dst = out / f"nufft_cpu_{level}.so"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        run([cxx, "-O2", "-std=c++17", "-fPIC", "-shared", "-fvisibility=hidden", f"-march={level}",
             f"-I{src / 'include'}", ROOT / "runtime" / "cpu" / "nufft.cpp",
             build / "src" / "libfinufft.a", build / "src" / "common" / "libfinufft_common.a",
             build / "src" / "libducc0.a", "-static-libstdc++", "-static-libgcc",
             "-Wl,--exclude-libs,ALL", "-Wl,-z,undefs", "-lpthread", "-lm", "-o", tmp])
        run([strip, "--strip-unneeded", tmp])
        os.replace(tmp, dst)
        print(f"{dst.name}: {dst.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
