"""Build the hand-written modules: the locally-low-rank prior
(runtime/low_rank.h), wavelets of any size (runtime/wavelet.h), the solvers
(runtime/solvers.h), steps of denoising networks and learned potentials
(runtime/group_norm.h, runtime/cuda/attention.cuh, potential.cuh), simulations
backwards (runtime/epg_adjoint.h), exchanging pools (runtime/pools.h), sampled
pulses (runtime/pulse.h), samples moved to the grid (runtime/igrog.h), rigid
motion (runtime/rigid.h), series seen by unknown coils (runtime/series.h),
trains that repeat (runtime/repeats.h),
gradient design (runtime/design) and the calls from Python (runtime/python).
Each is one small library per CPU instruction level and, with NVCC set to
NVIDIA's compiler, one for CUDA; gradient design and the calls run on the host
only.  The calls are an extension in the stable ABI of Python 3.10, so any
Python from there on builds it for all.

    python tools/build_modules.py [--target TARGET] [--only NAME ...] [output directory]

The toolchains are those of tools/toolchain.py, as for tools/build_nufft.py:
the CPU libraries bind to PyTorch's OpenMP runtime, and the CUDA one carries
PTX for the driver to compile and the CUDA runtime, linked statically.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sysconfig
import tempfile

from toolchain import (
    FOREIGN,
    ROOT,
    TARGETS,
    _level_flags,
    host_target,
    python_stub,
    run,
    toolchain,
)

# A plain tuple: build_wheel.py reads it without running this file.
MODULES = (
    "call",
    "design",
    "low_rank",
    "networks",
    "solvers",
    "solvers64",
    "wavelet",
    "epg_adjoint",
    "pools",
    "pulse",
    "igrog",
    "rigid",
    "sampled",
    "series",
    "repeats",
    "trains",
    "rules",
)
# Modules that are another one's sources with other settings.
VARIANTS = {"solvers64": ("solvers", ["-DMRLANG_REAL=double"])}
# Modules with no version for cards.
HOST_ONLY = ("call", "design", "trains", "rules")
# Modules whose sums are not contracted into fused multiply-adds: the sweep of
# gradient design decides by comparisons, and gives the same waveform at every
# instruction level, and as pypulseqpp, only if its arithmetic is the same.  The
# planner, which is in ``call``, is to choose the same everywhere too.
EXACT = ("design", "trains", "call")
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
    parser.add_argument("--only", nargs="+", choices=MODULES, default=MODULES)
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

        for name in args.only:
            source, defines = VARIANTS.get(name, (name, []))
            src = ROOT / "runtime" / "cpu" / f"{source}.cpp"
            if name == "call":
                src = ROOT / "runtime" / "python" / "call.cpp"
                defines = [f"-I{sysconfig.get_path('include')}"]
            for level in target.levels:
                dst = out / f"{name}_cpu_{level}{target.suffix}"
                obj = dst.with_suffix(f".{os.getpid()}.o")
                contract = "off" if name in EXACT else "fast"
                fast = [f"-ffp-contract={contract}", "-fno-math-errno"]
                fast += ["-Wno-psabi", *defines]  # vectors stay inside the library
                fast += _level_flags(level, zig=target.name == "macos-arm64")
                if target.name in FOREIGN:
                    cc = tools["c++"]
                    flags = ["-O3", "-std=c++17", "-fvisibility=hidden", *omp.split()]
                    compat = ROOT / "runtime" / "compat" / "dispatch_deinit.h"
                    flags += ["-include", compat]
                    run([cc, *flags, *fast, "-c", src, "-o", obj])
                    libs = python_stub(target, work) if name == "call" else [stub]
                    run([cc, "-shared", "-s", *link_flags, obj, *libs, "-o", dst])
                    obj.unlink()
                    print(f"{dst.name}: {dst.stat().st_size / 2**10:.0f} KiB")
                else:  # linked without an OpenMP runtime: PyTorch's
                    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
                    run([cxx, *FLAGS, "-fopenmp", *fast, "-c", src, "-o", obj])
                    run([cxx, obj, *LINK, "-lm", "-o", tmp])
                    obj.unlink()
                    finish(tmp, dst)
            if nvcc and name not in HOST_ONLY:
                toolkit = pathlib.Path(nvcc).resolve().parent.parent
                cudart = next(toolkit.glob("**/libcudart_static.a"))
                dst = out / f"{name}_cuda.so"
                tmp = dst.with_suffix(f".{os.getpid()}.tmp")
                obj = tmp.with_suffix(".o")
                src = ROOT / "runtime" / "cuda" / f"{source}.cu"
                host = ["-Xcompiler", "-fPIC", "-Xcompiler", "-fvisibility=hidden"]
                arch = ["-gencode", "arch=compute_60,code=compute_60"]
                run([nvcc, "-O3", "-std=c++17", "-ccbin", cxx, *arch, *host, *defines, "-c", src, "-o", obj])  # fmt: skip # noqa: E501
                run([cxx, obj, cudart, *LINK, "-lpthread", "-ldl", "-lrt", "-o", tmp])
                obj.unlink()
                finish(tmp, dst)

    if nvcc and args.only == MODULES:
        paired(out, nvcc, cxx, finish)


def mathdx_notices(mathdx: pathlib.Path, out: pathlib.Path) -> None:
    """What paired_cuda.so and lines_fast_cuda.so have compiled in asks to
    travel with them: MathDx's cuFFTDx under NVIDIA's licence, which lets
    its headers be distributed compiled into an application, and CUTLASS
    under BSD-3-Clause.  Both are copied from the installed package, and
    build_wheel.py ships them."""
    licence = next(mathdx.parent.parent.glob("nvidia_mathdx-*/licenses/LICENSE.txt"))
    (out / "LICENSE.mathdx.txt").write_text(
        "paired_cuda.so and lines_fast_cuda.so contain code from NVIDIA MathDx\n"
        "(cuFFTDx).  That code is\n"
        "not under mrlang's MIT licence: it stays under NVIDIA's terms, below, and\n"
        "is licensed only for use on systems with NVIDIA GPUs.\n\n"
        + licence.read_text()
    )
    # CUTLASS states its licence at the head of its headers, not in a file.
    header = mathdx / "external" / "cutlass" / "include" / "cutlass" / "cutlass.h"
    text = header.read_text()
    (out / "LICENSE.cutlass.txt").write_text(text[: text.index("*/") + 2] + "\n")


def paired(out: pathlib.Path, nvcc: str, cxx: str, finish) -> None:
    """bartorch's pair kernels (runtime/cuda/paired/ops, unchanged copies of
    its src/csrc/ops/paired*.cu) as paired_cuda.so.  They are cuFFTDx
    kernels, compiled per cubic grid size and per number of coefficients, as
    bartorch's CMakeLists.txt does (BARTORCH_PAIRED_SIZES and _RANKS); the
    headers come with ``pip install nvidia-mathdx``.  Without them the
    library is not built and mrlang runs its generated kernels."""
    import importlib.util
    import tempfile

    spec = importlib.util.find_spec("nvidia")
    roots = list(spec.submodule_search_locations) if spec else []
    mathdx = next(
        (
            pathlib.Path(r) / "mathdx"
            for r in roots
            if (pathlib.Path(r) / "mathdx" / "include" / "cufftdx.hpp").exists()
        ),  # noqa: E501
        None,
    )
    if mathdx is None:
        print("paired_cuda.so: skipped, no nvidia-mathdx headers")
        return
    mathdx_notices(mathdx, out)
    sizes = os.environ.get("MRLANG_PAIRED_SIZES", "32 192 256").split()
    ranks = os.environ.get("MRLANG_PAIRED_RANKS", "1 4").split()
    archs = os.environ.get("MRLANG_PAIRED_ARCHS", "86 89").split()
    src = ROOT / "runtime" / "cuda" / "paired"
    toolkit = pathlib.Path(nvcc).resolve().parent.parent
    cudart = next(toolkit.glob("**/libcudart_static.a"))
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        (work / "paired_sizes.h").write_text(
            "#define BARTORCH_PAIRED_SIZES(X) "
            + " ".join(f"X({n})" for n in sizes)
            + "\n#define BARTORCH_PAIRED_RANKS(X) "
            + " ".join(f"X({r})" for r in ranks)
            + "\n"
        )
        lengths = os.environ.get(
            "MRLANG_OCTET_SIZES", "32 64 128 192 256 384 512"
        ).split()
        (work / "octet_sizes.h").write_text(
            "#define BARTORCH_OCTET_SIZES(X) "
            + " ".join(f"X({n})" for n in lengths)
            + "\n"
        )
        units = [src / "ops" / "paired.cu", src / "ops" / "octet.cu", src / "glue.cu"]
        for r in ranks:
            unit = work / f"paired_rank_{r}.cu"
            unit.write_text(
                f'#define BARTORCH_PAIRED_RANK {r}\n#include "ops/paired_rank.cu"\n'
            )
            units.append(unit)
        flags = ["-O3", "-std=c++17", "-ccbin", cxx, "-Xcompiler", "-fPIC"]
        for a in archs:
            flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        flags += [f"-DBARTORCH_PAIRED_SM={archs[-1]}0"]
        flags += [f"-DMRLANG_PAIRED_ARCHS=_{'_'.join(archs)}"]
        cutlass = mathdx / "external" / "cutlass" / "include"
        for d in (src, src / "shim", work, mathdx / "include", cutlass):
            flags += ["-I", d]
        objs = []
        for unit in units:
            obj = work / (unit.stem + ".o")
            run([nvcc, *flags, "-c", unit, "-o", obj])
            objs.append(obj)
        dst = out / "paired_cuda.so"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        run([cxx, *objs, cudart, *LINK, "-lpthread", "-ldl", "-lrt", "-o", tmp])
        finish(tmp, dst)


if __name__ == "__main__":
    main()
