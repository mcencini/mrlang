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

FINUFFT is fetched at the commit bartorch ships, built on its DUCC0 path (no
FFTW, which is GPL) with the transforms themselves handed to the mrlang runtime
(runtime/cpu/finufft_fft.h), and with OpenMP, but linked without an OpenMP
runtime: the calls bind to the runtime PyTorch already has in the process, so
both share one thread pool.

With NVCC set to NVIDIA's compiler, cuFINUFFT is built too, into
nufft_cuda.so.  That is the one step of mrlang that needs the CUDA toolkit,
and only where the module is built: device code is emitted as portable PTX
(compute_60), which the driver compiles for the card on first use, with machine
code for A100, A40 and the RTX 30 and 40 series beside it, the CUDA runtime is
linked statically, and cuFFT is the one PyTorch ships.  The shipped module was
built with conda-forge's cuda-nvcc 12.4, cuda-cudart-static and libcufft-dev,
and GCC 12. Set MRLANG_SEPARABLE_POINTS=1 at build time to use the
generic separable sampling pass in place of the original inner loops.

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

import cuda_provenance
from build_modules import READY
from toolchain import (
    FOREIGN,
    ROOT,
    TARGETS,
    Target,
    _level_flags,
    host_target,
    run,
    toolchain,
)

FINUFFT_URL = "https://github.com/flatironinstitute/finufft.git"
FINUFFT_COMMIT = "b3584138f9795c30bec5510f0c177deeb5aca7ee"  # the commit bartorch pins


def fetch(src: pathlib.Path) -> None:
    if not (src / "CMakeLists.txt").is_file():
        src.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "-q", FINUFFT_URL, src])
    # -f: undoes share_fft and the CUDA patch of an earlier build.
    run(["git", "-C", src, "checkout", "-q", "-f", FINUFFT_COMMIT])


def better_kernel(include: pathlib.Path) -> None:
    """cuFINUFFT with the kernel of FINUFFT's CPU side at an upsampling of 1.25
    (tools/nufft_kernel.py): its polynomials, and the function whose transform
    the image is divided by.  It is the other change to cuFINUFFT."""
    shutil.copy(
        ROOT / "runtime" / "cuda" / "nufft_kernel_125.inc",
        include / "contrib" / "ker_lowupsampfac_horner_allw_loop.inc",
    )
    header = include / "spreadinterp.hpp"
    text = header.read_text()
    ours = """  if (spopts.upsampfac == 1.25) // set_kernel_shape_given_ns, kerformula 8
    return finufft::common::PSWF0(3.141592653589793 * spopts.nspread * 0.6 - 0.05)(z);
"""
    if ours in text:
        return
    anchor = "  return exp(T(spopts.beta) * (sqrt(T(1.0) - z * z) - T(1.0)));\n"
    first = "#include <finufft_common/spread_opts.h>\n"
    if text.count(anchor) != 1:
        sys.exit("spreadinterp.hpp is not as expected: cannot change the kernel")
    text = text.replace(anchor, ours + anchor)
    text = text.replace(first, "#include <finufft_common/pswf.h>\n" + first)
    header.write_text(text)


def ducc_notice(source: pathlib.Path) -> str:
    """DUCC0's LICENSE file is the GPL; the files FINUFFT compiles are each
    BSD-3-Clause OR GPL-2.0-or-later and are used under the first, whose text
    their headers carry (bartorch, cmake/finufft.cmake)."""
    text = (source / "src" / "ducc0" / "fft" / "fft.h").read_text()
    start, end = text.find("Copyright (C)"), text.find("*/")
    bsd, bsd_end = text.find("All rights reserved."), text.find("SUCH DAMAGE.")
    if not 0 <= start < end < bsd < bsd_end:
        sys.exit("DUCC0's BSD-3-Clause notice is not where fft.h used to carry it")
    return (
        "The DUCC0 sources compiled into this library are licensed\n"
        "BSD-3-Clause OR GPL-2.0-or-later, and are used under BSD-3-Clause.\n\n"
        f"{text[start:end]}\n\n{text[bsd:bsd_end]}SUCH DAMAGE.\n"
    )


def ship_licenses(src: pathlib.Path, cpm: pathlib.Path, out: pathlib.Path) -> None:
    """The wheel carries the notices of what it compiles in, following
    bartorch's list (pyproject.toml's license-files and cmake/finufft.cmake):
    FINUFFT's LICENSE and NOTICE and those of the dependencies it fetched."""
    shutil.copy(src / "LICENSE", out / "LICENSE.finufft.txt")
    shutil.copy(src / "NOTICE", out / "LICENSE.finufft.NOTICE.txt")
    for dependency in sorted(cpm.glob("*")):
        for source in sorted(dependency.glob("*/")):
            if dependency.name.lower() == "ducc0":
                (out / "LICENSE.ducc0.txt").write_text(ducc_notice(source))
            elif (source / "LICENSE").is_file():
                name = f"LICENSE.{dependency.name.lower()}.txt"
                shutil.copy(source / "LICENSE", out / name)


def foreign(target: Target, out: pathlib.Path, work: pathlib.Path) -> None:
    """The modules that bind to PyTorch's LLVM or Intel OpenMP runtime."""
    work = work / target.name
    src = work.parent / "finufft"
    cpm = work.parent / "cpm"
    fetch(src)
    share_fft(src)
    lock_planes(src)
    tools, omp, link_flags, stub = toolchain(target, work)
    system = []
    if target.name == "macos-arm64":
        system = ["-DCMAKE_SYSTEM_NAME=Darwin", "-DCMAKE_SYSTEM_PROCESSOR=arm64"]
    for level in target.levels:
        build = work / level
        arch = _level_flags(level, zig=target.name == "macos-arm64")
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
                f"-DFINUFFT_ARCH_FLAGS={';'.join(arch)}",  # a list to CMake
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
        ducc = next(cpm.glob("ducc0/*/src"))
        obj = build / "mrlang_nufft.o"
        compile_flags = ["-O3", "-std=c++17", "-fvisibility=hidden", *arch]
        compile_flags += ["-DMRLANG_FOREIGN_OPENMP", *omp.split()]
        run(
            [tools["c++"], *compile_flags, f"-I{src / 'include'}", f"-I{ducc}"]
            + ["-c", ROOT / "runtime" / "cpu" / "nufft.cpp", "-o", obj]
        )
        dst = out / f"nufft_cpu_{level}{target.suffix}"
        run(
            [tools["c++"], "-shared", "-s", *link_flags, obj, *libraries, stub]
            + ["-o", dst]
        )
        print(f"{dst.name}: {dst.stat().st_size / 2**20:.1f} MiB")
    ship_licenses(src, cpm, out)


def share_fft(src: pathlib.Path) -> None:
    """Send FINUFFT's transforms to the runtime: its ducc0::c2c calls become
    those of runtime/cpu/finufft_fft.h.  runtime/cpu/nufft.cpp takes a plan's
    steps one by one, so it is named a friend there.  The other change
    to its CPU code is ``lock_planes``."""
    header = src / "include" / "finufft" / "plan.hpp"
    text = header.read_text()
    anchor = "template<typename TF> struct FINUFFT_PLAN_T { // the main plan class"
    start = text.find("\nprivate:\n", text.find(anchor))
    if anchor not in text or start < 0:
        sys.exit("finufft/plan.hpp is not as expected: cannot add the friend")
    friend = "\n  friend struct ::mrlang_steps;\n"
    header.write_text(
        text[:start].replace(anchor, "struct mrlang_steps;\n" + anchor)
        + friend
        + text[start:]
    )
    path = src / "src" / "fft.cpp"
    text = path.read_text()
    include = '#include "ducc0/fft/fftnd_impl.h"\n'
    ours = f'#include "{ROOT / "runtime" / "cpu" / "finufft_fft.h"}"\n'
    if include not in text or text.count("ducc0::c2c(") != 18:
        sys.exit("finufft/src/fft.cpp is not as expected: cannot share the FFT")
    text = text.replace(include, ours).replace("ducc0::c2c(", "mrlang_fft::c2c(")
    path.write_text(text)


def lock_planes(src: pathlib.Path) -> None:
    """FINUFFT's image-to-grid step adds the threads' own pieces of the grid under
    one lock, and from 11 threads on with a compare-and-swap for each number, so it
    hardly gains from more threads.  Here every plane (in 2-D every row) of the grid
    has a lock, as every row has in ducc0/nufft/spreadinterp_impl.h
    (``HelperNu2u::dump``)."""
    include = src / "include" / "finufft"

    def change(name: str, *pairs: tuple[str, str]) -> None:
        text = (include / name).read_text()
        for old, new in pairs:
            if text.count(old) != 1:
                sys.exit(f"finufft/{name} is not as expected: cannot lock its planes")
            text = text.replace(old, new)
        (include / name).write_text(text)

    change(
        "plan.hpp",
        (
            "TF *FINUFFT_RESTRICT data_uniform,\n"
            "                           const TF *du0) const;",
            "TF *FINUFFT_RESTRICT data_uniform,\n"
            "                           const TF *du0,\n"
            "                           my_omp_lock_t *locks = nullptr) const;",
        ),
    )
    size = "UBIGINT size3, TF *FINUFFT_RESTRICT data_uniform, const TF *du0"
    change("spread.hpp", (f"{size}) const", f"{size}, my_omp_lock_t *locks) const"))
    change(
        "spread.hpp",
        (
            "    for (UBIGINT dy = 0; dy < size2; dy++) {\n"
            "      const auto oy = N1 * o2[dy] + oz; // off due to y & z (0 in 1D)\n",
            "    if (locks && N3 > 1) MY_OMP_SET_LOCK(&locks[o3[dz]]);\n"
            "    for (UBIGINT dy = 0; dy < size2; dy++) {\n"
            "      if (locks && N3 == 1) MY_OMP_SET_LOCK(&locks[o2[dy]]);\n"
            "      const auto oy = N1 * o2[dy] + oz; // off due to y & z (0 in 1D)\n",
        ),
        (
            "        accumulate(out[j + o], in[j]);\n      }\n    }\n",
            "        accumulate(out[j + o], in[j]);\n      }\n"
            "      if (locks && N3 == 1) MY_OMP_UNSET_LOCK(&locks[o2[dy]]);\n    }\n"
            "    if (locks && N3 > 1) MY_OMP_UNSET_LOCK(&locks[o3[dz]]);\n",
        ),
    )
    change(
        "spreadinterp.hpp",
        (
            "        needs_guard && std::min((UBIGINT)nthr, nb) > "
            "(UBIGINT)m.spopts.atomic_threshold;",
            "        false; // a lock for every plane instead (mrlang)\n"
            "    const UBIGINT planes = N3 > 1 ? N3 : N2;",
        ),
        ("!use_atomic ? batchSize : 0", "!use_atomic ? batchSize * planes : 0"),
        ("            MY_OMP_SET_LOCK(&locks[ib]);\n", ""),
        ("            MY_OMP_UNSET_LOCK(&locks[ib]);\n", ""),
        (
            "            add_wrapped_subgrid<false>(offset1, offset2, offset3, "
            "padded_size1, size1,\n"
            "                                       size2, size3, out, du0.data());\n"
            "          } else {",
            "            add_wrapped_subgrid<false>(offset1, offset2, offset3, "
            "padded_size1, size1,\n"
            "                                       size2, size3, out, du0.data(),\n"
            "                                       &locks[ib * planes]);\n"
            "          } else {",
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mrlang's NUFFT modules.")
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    parser.add_argument("--target", choices=sorted(TARGETS), default=host_target().name)
    args = parser.parse_args()
    target = TARGETS[args.target]
    out = args.out or ROOT / "src" / "mrlang" / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(os.environ.get("MRLANG_NUFFT_BUILD", ROOT / "build" / "nufft"))
    if target.name in FOREIGN:
        foreign(target, out, work)
        return
    if target != host_target():
        sys.exit(f"the {target.name} modules are built on that platform")
    cc, cxx = os.environ.get("CC", "gcc"), os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    src = work / "finufft"
    fetch(src)
    share_fft(src)
    lock_planes(src)
    ducc = None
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
                f"-DFINUFFT_ARCH_FLAGS={';'.join(_level_flags(level))}",
                "-DFINUFFT_ENABLE_INSTALL=OFF",
                f"-DCPM_SOURCE_CACHE={work / 'cpm'}",
            ],
            stdout=subprocess.DEVNULL,
        )
        run(["cmake", "--build", build], stdout=subprocess.DEVNULL)
        ducc = ducc or next((work / "cpm").glob("ducc0/*/src"))
        dst = out / f"nufft_cpu_{level}.so"
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        obj = build / "mrlang_nufft.o"
        # Apart from linking, which must not bring an OpenMP runtime in.
        run(
            [cxx, "-O3", "-std=c++17", "-fPIC", "-fopenmp", "-fvisibility=hidden"]
            + [*_level_flags(level), f"-I{src / 'include'}", f"-I{ducc}"]
            + ["-c", ROOT / "runtime" / "cpu" / "nufft.cpp", "-o", obj]
        )
        run(
            [
                cxx,
                "-shared",
                obj,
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
        # runtime/cuda/nufft_sense.cu makes the transforms from the plan's
        # private members, so it is named a friend there.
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
        better_kernel(src / "include" / "cufinufft")
        # Text for any card, and machine code beside it: without that the driver
        # compiled all of it before a user's first gridding, a Toeplitz function's too.
        portable = ["-gencode", "arch=compute_60,code=compute_60", *READY]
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
                "-DCMAKE_CUDA_ARCHITECTURES=OFF",
                f"-DCMAKE_CUDA_FLAGS={' '.join(portable)}",
                f"-DCPM_SOURCE_CACHE={work / 'cpm'}",
            ],
            stdout=subprocess.DEVNULL,
        )
        run(["cmake", "--build", build], stdout=subprocess.DEVNULL)
        # What cuFFT links into its kernels when a plan is made, as LTO-IR
        # (tools/build_lines.py, `callbacks`).
        fine = ROOT / "runtime" / "cuda" / "nufft_callbacks.cu"
        lto, image = build / "mrlang_fine.fatbin", build / "mrlang_fine.image.h"
        run(
            [nvcc, "-O3", "-std=c++17", "-ccbin", cxx, "-dc", "-fatbin"]
            + ["-gencode=arch=compute_60,code=lto_60", "-o", lto, fine]
        )
        image.write_text(
            "__attribute__((aligned(16))) static const unsigned char "
            f"mrlang_fine_image[] = {{{','.join(map(str, lto.read_bytes()))}}};\n"
        )
        # The transforms, compiled exactly as cuFINUFFT's own execute.cu.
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
        cmd.append(f'-DMRLANG_FINE_IMAGE="{image}"')
        if os.environ.get("MRLANG_SEPARABLE_POINTS") == "1":
            cmd.append("-DMRLANG_SEPARABLE_POINTS")
        subprocess.run(cmd, check=True, cwd=entry["directory"])
        # Fingerprint the actual compile command without temporary build paths.
        flags = [
            c.replace(str(build), "<build>").replace(str(src), "<src>") for c in cmd[1:]
        ]
        info = cuda_provenance.description(nvcc, cxx, cudart, flags, "nufft")
        stamp = cuda_provenance.stamp(build, cxx, info)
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
                stamp,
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
        ship_licenses(src, work / "cpm", out)  # cuFINUFFT fetches more


if __name__ == "__main__":
    main()
