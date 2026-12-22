"""Build the hand-written modules: the locally-low-rank prior
(runtime/low_rank.h), wavelets of any size (runtime/wavelet.h), the solvers
(runtime/solvers.h) and gradient design (runtime/design).  Each is one small
library per CPU instruction level and, with NVCC set to NVIDIA's compiler, one
for CUDA; gradient design runs on the host only.

    python tools/build_modules.py [output directory]

The toolchain is that of tools/build_nufft.py (CC, CXX, STRIP and NVCC): the
CPU libraries bind to PyTorch's OpenMP runtime, and the CUDA one carries PTX
for the driver to compile and the CUDA runtime, linked statically.
"""

from __future__ import annotations

import os
import pathlib
import sys

from build_nufft import ROOT, run
from mrlang._compile import CPU_LEVELS

MODULES = ("design", "low_rank", "solvers", "wavelet")
# Modules with no version for cards.
HOST_ONLY = ("design",)
# Modules whose sums are not contracted into fused multiply-adds: the sweep of
# gradient design decides by comparisons, and gives the same waveform at every
# instruction level, and as pypulseqpp, only if its arithmetic is the same.
EXACT = ("design",)
FLAGS = ["-O3", "-std=c++17", "-fPIC", "-fvisibility=hidden"]
LINK = [
    "-shared",
    "-static-libstdc++",
    "-static-libgcc",
    "-Wl,--exclude-libs,ALL",
    "-Wl,-z,undefs",
]


def main() -> None:
    out = (
        pathlib.Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "src" / "mrlang" / "_kernels"
    )
    out.mkdir(parents=True, exist_ok=True)
    cxx, strip = os.environ.get("CXX", "g++"), os.environ.get("STRIP", "strip")
    nvcc = os.environ.get("NVCC")

    def finish(tmp: pathlib.Path, dst: pathlib.Path) -> None:
        run([strip, "--strip-unneeded", tmp])
        os.replace(tmp, dst)
        print(f"{dst.name}: {dst.stat().st_size / 2**10:.0f} KiB")

    for name in MODULES:
        for level in CPU_LEVELS:
            dst = out / f"{name}_cpu_{level}.so"
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            obj = tmp.with_suffix(".o")
            src = ROOT / "runtime" / "cpu" / f"{name}.cpp"
            fast = [
                "-fopenmp",
                "-ffp-contract=off" if name in EXACT else "-ffp-contract=fast",
                "-fno-math-errno",
                "-Wno-psabi",  # vectors are only passed inside the library
                f"-march={level}",
            ]
            run([cxx, *FLAGS, *fast, "-c", src, "-o", obj])
            run([cxx, obj, *LINK, "-lm", "-o", tmp])  # no OpenMP runtime: PyTorch's
            obj.unlink()
            finish(tmp, dst)
        if nvcc and name not in HOST_ONLY:
            toolkit = pathlib.Path(nvcc).resolve().parent.parent
            cudart = next(toolkit.glob("**/libcudart_static.a"))
            dst = out / f"{name}_cuda.so"
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            obj = tmp.with_suffix(".o")
            src = ROOT / "runtime" / "cuda" / f"{name}.cu"
            host = ["-Xcompiler", "-fPIC", "-Xcompiler", "-fvisibility=hidden"]
            arch = ["-gencode", "arch=compute_60,code=compute_60"]
            run([nvcc, "-O3", "-std=c++17", "-ccbin", cxx, *arch, *host, "-c", src, "-o", obj])  # fmt: skip # noqa: E501
            run([cxx, obj, cudart, *LINK, "-lpthread", "-ldl", "-lrt", "-o", tmp])
            obj.unlink()
            finish(tmp, dst)


if __name__ == "__main__":
    main()
