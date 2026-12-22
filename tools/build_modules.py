"""Build the hand-written modules: the locally-low-rank prior
(runtime/low_rank.h), wavelets of any size (runtime/wavelet.h) and the solvers
(runtime/solvers.h).  Each is one small
library per CPU instruction level and, with NVCC set to NVIDIA's compiler, one
for CUDA.

    python tools/build_modules.py [--target TARGET] [output directory]

The toolchains are those of tools/toolchain.py, as for tools/build_nufft.py:
the CPU libraries bind to PyTorch's OpenMP runtime, and the CUDA one carries
PTX for the driver to compile and the CUDA runtime, linked statically.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import tempfile

from toolchain import (
    FOREIGN,
    ROOT,
    TARGETS,
    _level_flags,
    host_target,
    run,
    toolchain,
)

MODULES = ("low_rank", "solvers", "wavelet")
FLAGS = ["-O3", "-std=c++17", "-fPIC", "-fvisibility=hidden"]
LINK = [
    "-shared",
    "-static-libstdc++",
    "-static-libgcc",
    "-Wl,--exclude-libs,ALL",
    "-Wl,-z,undefs",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the hand-written modules.")
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    parser.add_argument("--target", choices=sorted(TARGETS), default=host_target().name)
    args = parser.parse_args()
    target = TARGETS[args.target]
    out = args.out or ROOT / "src" / "mrlang" / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    cxx, strip = os.environ.get("CXX", "g++"), os.environ.get("STRIP", "strip")
    nvcc = os.environ.get("NVCC") if target.name == "linux-x86_64" else None

    def finish(tmp: pathlib.Path, dst: pathlib.Path) -> None:
        run([strip, "--strip-unneeded", tmp])
        os.replace(tmp, dst)
        print(f"{dst.name}: {dst.stat().st_size / 2**10:.0f} KiB")

    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        if target.name in FOREIGN:
            tools, omp, link_flags, stub = toolchain(target, work)
        elif target != host_target():
            parser.error(f"the {target.name} modules are built on that platform")

        for name in MODULES:
            src = ROOT / "runtime" / "cpu" / f"{name}.cpp"
            for level in target.levels:
                dst = out / f"{name}_cpu_{level}{target.suffix}"
                obj = dst.with_suffix(f".{os.getpid()}.o")
                fast = ["-ffp-contract=fast", "-fno-math-errno"]
                fast.append("-Wno-psabi")  # vectors stay inside the library
                fast += _level_flags(level, zig=target.name == "macos-arm64")
                if target.name in FOREIGN:
                    cc = tools["c++"]
                    flags = ["-O3", "-std=c++17", "-fvisibility=hidden", *omp.split()]
                    run([cc, *flags, *fast, "-c", src, "-o", obj])
                    run([cc, "-shared", "-s", *link_flags, obj, stub, "-o", dst])
                    obj.unlink()
                    print(f"{dst.name}: {dst.stat().st_size / 2**10:.0f} KiB")
                else:  # linked without an OpenMP runtime: PyTorch's
                    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
                    run([cxx, *FLAGS, "-fopenmp", *fast, "-c", src, "-o", obj])
                    run([cxx, obj, *LINK, "-lm", "-o", tmp])
                    obj.unlink()
                    finish(tmp, dst)
            if nvcc:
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
