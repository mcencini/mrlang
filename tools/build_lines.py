# ruff: noqa: B023, E402, E501, F821, UP038
"""Build lines_cuda.so: the catalog's forms the compiler can write as fused
line-transform kernels (mrlang-opt --mri-emit-lines, runtime/cuda/lines).

    NVCC=... CXX=... python tools/build_lines.py [out]

The two halves can run on different machines, as the wheels are built: the
compiler where LLVM 18 is, nvcc where the oldest glibc is.

    python tools/build_lines.py --emit DIR          # the kernels' CUDA C++
    python tools/build_lines.py --units DIR [out]   # compiled into the library
    python tools/build_lines.py --units DIR --share 2/6   # a sixth of it, to MRLANG_OBJECTS

With --host they build the CPU libraries in its place (--emit DIR --host
writes only the forms those take).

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
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import build_kernels
import build_modules
import cuda_provenance
from mrlang import _packed, _runtime
from mrlang._between import spoke_catalog
from mrlang._compile import symbol, tool
from objects import compiled


def parts(unit: pathlib.Path, whole) -> list[tuple]:
    """A unit with each of the parts it says it has (MRLANG_FIRST, lines.cuh): the driver
    translates a file at a time.  ``whole``: with NVIDIA's transform it has none."""
    said = None if whole else re.search(r"/\* parts:([\d ]+) \*/", unit.read_text())
    if not said:
        return [(unit, None)]
    numbers = [int(k) for k in said[1].split()]
    return [(unit, k) for k in (range(numbers[0]) if len(numbers) == 1 else numbers)]


#: The launches of a pass that units name (lines.cuh, plane.cuh, cube.cuh, chain.cuh),
#: with the header that has them and the parts that hold their kernels.
LAUNCHES = {
    "KINDS": ("lines", range(1, 4)),
    "PLANES_OF": ("lines", range(4, 10)),
    "CUBES": ("cube", range(4, 9)),
    "CHAINS": ("chain", range(4, 9)),
}
LAUNCH = re.compile(rf"^MRLANG_({'|'.join(LAUNCHES)})\((.*)\)$", re.M)
PASS = re.compile(r"^#ifndef MRLANG_HAS_(\w+)\n.*?^#endif /\* \1 \*/\n", re.M | re.S)


def passes_apart(units: list[pathlib.Path], work: pathlib.Path) -> list[pathlib.Path]:
    """The units with every pass that several have (``Shared``, EmitLines.cpp) as a unit
    of its own, written into ``work``; each keeps its host's side and what only it has.
    """
    out, seen = [], {}
    for unit in units:
        text = unit.read_text()
        said = re.search(r"/\* parts: (\d+) \*/", text)
        blocks = {m[1]: m[0] for m in PASS.finditer(text)}
        if not said or not blocks:
            out.append(unit)
            continue
        own = set(range(4, int(said[1])))  # what other launches may be in
        kept = {0}
        for launch in LAUNCH.finditer(text):
            header, those = LAUNCHES[launch[1]]
            those = [k for k in those if k < 7 or "ROWS" not in launch[2]]
            own -= set(those) if launch[1] != "KINDS" else set()
            given = [a.strip() for a in launch[2].split(",")]
            names = [
                a.partition("::")[2] for a in given if a.startswith("mrlang_passes")
            ]
            if not names and "mrlang_lines::Plain" not in given:
                kept |= set(those)
                continue
            if launch[0] in seen:
                continue
            needed = list(names)  # with what these are made of, as the unit has it
            for name in needed:
                more = re.findall(r"\b\w+_[0-9a-f]{16}\b", blocks[name])
                needed += [
                    n for n in dict.fromkeys(more) if n in blocks and n not in needed
                ]
            made = "\n".join(b for n, b in blocks.items() if n in needed)
            name = hashlib.sha256(launch[0].encode()).hexdigest()[:20]
            seen[launch[0]] = work / f"pass_{name}.cu"
            seen[launch[0]].write_text(
                "/* A pass that several kernels have (tools/build_lines.py). */\n"
                f'#include <math.h>\n#include "{header}.cuh"\n\n'
                f"using namespace mrlang_lines;\n\n{made}\n{launch[0]}\n\n"
                f"/* parts: {' '.join(map(str, those))} */\n"
            )
        kept |= own
        lean = work / f"{unit.stem}.host.cu"
        mine = " ".join(map(str, sorted(kept)))
        # One number alone would be how many there are.
        mine = "1" if kept == {0} else mine
        lean.write_text(text.replace(said[0], f"/* parts: {mine} */"))
        out.append(lean)
    return out + list(seen.values())


#: Passes of our own transform that all units share (runtime/cuda/lines).
OWN = "fold", "wavelet", "blocks", "grid", "half_made", "acquired", "any"


def emitted(work: pathlib.Path, only: str = "", names=()) -> list[pathlib.Path]:
    """The CUDA C++ of every catalog form the pass takes (with `only`: of
    those whose text has it; with `names`: of those symbols)."""
    opt = tool("MRLANG_OPT", str(ROOT / "build" / "compiler" / "mrlang-opt"))
    units = []
    seen = set()
    build_kernels.every_form_is_there()
    ops = build_kernels.catalog() + build_kernels.model_catalog()
    ops += build_kernels.grid_catalog() + build_kernels.made_catalog()
    ops += build_kernels.line_catalog() + build_kernels.ramp_catalog()
    for text, even in build_kernels.both_parities(ops):
        # The pass decides which forms it takes.  A form with a centred
        # transform is taken in its even spelling (the lengths the kernels
        # transform are even); one without is the same for either parity.
        # Every kernel goes under the even form's symbol.
        lines = any(f"mri.{op}" in text for op in ("fft", "fold", "dwt"))
        if not even or text in seen or not lines or only not in text:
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
    for text in spoke_catalog():  # the kernels of models are not found by a transform
        name = symbol(text, False)
        if only in text and (not names or name in names):
            units.append(work / f"{name}.cu")
            spokes(text, name, units[-1])
    return units


def spokes(text: str, name: str, unit: pathlib.Path) -> None:
    """Writes the kernel that has the model ``text`` (mrlang._between.spoke_form) inside
    the encoding of images of few samples."""
    opt = tool("MRLANG_OPT", str(ROOT / "build" / "compiler" / "mrlang-opt"))
    src = unit.with_suffix(".mlir")
    src.write_text(text.replace("@mrlang_kernel(", f"@{name}(", 1))
    passes = ["--canonicalize", "--mri-lower-to-linalg", "--mri-share-places"]
    run = [opt, str(src), *passes, f"--mri-emit-spokes=output={unit}"]
    subprocess.run([*run, "-o", os.devnull], check=True)


#: Headers of kernels that a processor has a way of its own for.
LINED = ("fold", "turns", "columns", "made", "series", "lined")


def host_units(work: pathlib.Path) -> list[pathlib.Path]:
    """What the CPU library holds: the zero-filled forms, those of flat
    images, which a thread takes whole (lines.cuh, `planes_apart`), and those
    at the image's own size that callbacks_cuda.so has as well: all threads at
    work on one coil's volumes (samples on the grid, 160^3, rank 4, 6 coils as
    kernels, 4 cores: 0.63 s and 431 MiB, where the plain kernel with a coil a
    thread took 1.23 s and 1474 MiB); and the regular patterns (fold.cuh)."""
    units = []
    for unit in emitted(work):
        if for_processors(unit):
            units.append(unit)
        else:
            unit.unlink()
    return units


ACQUIRED = '"lined.cuh"'  # acquired lines


def for_cards(units: list[pathlib.Path]) -> list[pathlib.Path]:
    """Those of the generated kernels that a card has.  The planes of places along the
    readout are a processor's (fold.cuh); maps made in columns and acquired lines have
    card kernels too."""

    def theirs(text: str) -> bool:
        made = (
            "Made maps" in text and '"columns.cuh"' not in text and ACQUIRED not in text
        )
        return made or "fold_planes(" in text

    return [u for u in units if not theirs(u.read_text())]


def for_processors(unit: pathlib.Path) -> bool:
    form = unit.with_suffix(".mlir").read_text()
    if "{rounded}" in form:  # processors round nothing
        return False
    text = unit.read_text()
    if "{corner}" in form or any(f'"{n}.cuh"' in text for n in LINED):
        return True
    others = "flat = same", "MRLANG_LINES_CALLBACKS", '"../../common/line_boundary.h"'
    return any(other in text for other in others)


def runtime_calls() -> list[str]:
    """What the CPU line kernels call in the runtime library: all that lines.cuh
    declares as shared."""
    text = (ROOT / "runtime" / "cuda" / "lines" / "lines.cuh").read_text()
    return re.findall(r'^extern "C" MRLANG_SHARED [^(]*?(\w+)\(', text, re.M)


def runtime_implib(work: pathlib.Path, level: str) -> pathlib.Path:
    """An import library of runtime_cpu_<level>.dll naming ``runtime_calls``
    alone: the one the runtime is built with also exports its C runtime,
    which clashes with the one linked into a C++ library."""
    name = f"runtime_cpu_{level}.dll"
    listed = work / f"runtime.{level}.def"
    calls = "".join(f"  {call}\n" for call in runtime_calls())
    listed.write_text(f"LIBRARY {name}\nEXPORTS\n{calls}")
    lib = work / f"runtime.{level}.lib"
    dlltool = os.environ.get("DLLTOOL", "llvm-dlltool")
    run = [dlltool, "-m", "i386:x86-64", "-d", str(listed), "-l", str(lib)]
    subprocess.run([*run, "-D", name], check=True)
    return lib


def host(
    out: pathlib.Path, given: pathlib.Path | None, target_name: str | None = None
) -> None:
    """lines_cpu_<level>.so (.dylib, .dll): the zero-filled forms with the host
    as the target of the same generated code (lines.cuh under
    MRLANG_LINES_LIBRARY: panels of lines, the CPU library's transform,
    the runtime's threads).  They bind to the runtime library of their level
    when loaded, as the plain kernels do; on Windows, which has no undefined
    symbols in a DLL, they are linked against an import library of it."""
    from toolchain import FOREIGN, TARGETS, _level_flags, host_target, toolchain

    target = TARGETS[target_name] if target_name else host_target()
    cxx = os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    lines = ROOT / "runtime" / "cuda" / "lines"
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        units = sorted(given.glob("*.cu")) if given else host_units(work)
        if not units:
            sys.exit("no kernels to compile")
        units += [lines / "support.cu", lines / "any.cu"]
        if target.name in FOREIGN:
            cxx = toolchain(target, work)[0]["c++"]
        elif target != host_target():
            sys.exit(f"the {target.name} line kernels are built on that platform")
        for level in target.levels:
            flags = ["-O3", "-std=c++17", "-DMRLANG_LINES_LIBRARY"]
            flags += ["-ffp-contract=fast", "-fno-math-errno", "-Wno-psabi"]
            flags += ["-fopenmp-simd"]  # loops over lanes (turns.cuh)
            flags += ["-I", str(lines)]
            flags += _level_flags(level, zig=target.name == "macos-arm64")
            if target.suffix == ".dll":
                flags.append("-D_USE_MATH_DEFINES")
            else:
                flags.append("-fPIC")

            def compile_(unit: pathlib.Path, flags=flags, level=level) -> pathlib.Path:
                obj = work / f"{unit.stem}.{level}.o"
                compiled([str(cxx), *flags, "-x", "c++"], unit, obj)
                return obj

            with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
                objs = list(pool.map(compile_, units))
            dst = out / f"lines_cpu_{level}{target.suffix}"
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            if target.name == "macos-arm64":
                link = ["-shared", "-s", "-Wl,-undefined,dynamic_lookup"]
            elif target.suffix == ".dll":
                link = ["-shared", "-s", "-static", str(runtime_implib(work, level))]
            else:
                link = [*build_modules.LINK, "-lm"]
            # Named in a file: 900 of them are more than a command of Windows holds.
            named = work / f"objects.{level}.txt"
            named.write_text("\n".join(f'"{obj.as_posix()}"' for obj in objs))
            subprocess.run([str(cxx), f"@{named}", *link, "-o", str(tmp)], check=True)
            if target.name not in FOREIGN:
                subprocess.run([strip, "--strip-unneeded", str(tmp)], check=True)
            os.replace(tmp, dst)
            size = dst.stat().st_size / 2**10
            print(f"{dst.name}: {len(units) - 2} kernels, {size:.0f} KiB")


#: The kernels shipped a second time with cuFFTDx as the transform of a line
#: (lines_fast_cuda.so): the Toeplitz normal with a real subspace function
#: kept as bfloat16, with all passes shared (`lines`) and in two and four
#: units by parity (the lean forms), at the lengths of 192^3 and 256^3
#: images.  Other forms, lengths and ranks run the same kernel with our own
#: transform from lines_cuda.so.
FAST = (
    "mrlang_k_7106e002d483dff470c4",
    "mrlang_k_9852e3ec380b41bbcc0b",
    "mrlang_k_e643141d6dcc8293c438",
    # The same with a run of every line kept (compress=True).
    "mrlang_k_f2f5af4647de9ed974ae",
    "mrlang_k_7c93f973bdc4518ed2fc",
    "mrlang_k_0a42b0a0b33b40a2f830",
)
FAST_LENGTHS = sorted(_runtime.FAST_LENGTHS)


def callbacks(out: pathlib.Path, units: list[pathlib.Path], work: pathlib.Path) -> None:
    """callbacks_cuda.so: the forms at the image's own size, with their load,
    middle and store as callbacks that cuFFT links into its own kernels
    (runtime/cuda/lines/callbacks.cuh).  Each unit is compiled first to LTO-IR,
    which leaves the callbacks, then to the kernel that holds it, as bartorch
    builds fft_callbacks_lto.cu into its library (CMakeLists.txt)."""
    units = [u for u in units if "MRLANG_LINES_CALLED" in u.read_text()]
    if not units:
        sys.exit("no kernels to compile")
    nvcc = os.environ.get("NVCC", "nvcc")
    cxx = os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    lines = ROOT / "runtime" / "cuda" / "lines"
    cudart = next(
        pathlib.Path(nvcc).resolve().parent.parent.glob("**/libcudart_static.a")
    )
    common = [nvcc, "-O3", "-std=c++17", "-ccbin", cxx, "-I", str(lines)]
    # The host's side of a unit leaves some of what the passes use alone.
    common += ["-diag-suppress", "177", "-DMRLANG_LINES_CALLBACKS"]
    ptx = ["-Xcompiler", "-fPIC", "-gencode", "arch=compute_60,code=compute_60"]

    lto_flags = [
        "-dc",
        "-fatbin",
        "-gencode=arch=compute_60,code=lto_60",
        "-DMRLANG_LINES_LTO",
    ]
    info = cuda_provenance.description(
        nvcc, cxx, cudart, [*common[1:], *ptx, *lto_flags], "callbacks"
    )

    def compile_(unit: pathlib.Path) -> pathlib.Path:
        obj, image = work / f"{unit.stem}.cb.o", work / f"{unit.stem}.fatbin"
        if unit.parent != lines:
            lto = [*lto_flags, "-o", str(image), str(unit)]
            subprocess.run([*common, *lto], check=True)
            data = image.read_bytes()
            header = work / f"{unit.stem}.image.h"
            header.write_text(
                "__attribute__((aligned(16))) static const unsigned char "
                f"mrlang_lto_image[] = {{{','.join(map(str, data))}}};\n"
            )
            given = ["-include", str(header), "-DMRLANG_LINES_IMAGE=mrlang_lto_image"]
            given += [f"-DMRLANG_LINES_IMAGE_BYTES={len(data)}"]
        else:
            given = []
        subprocess.run(
            [*common, *ptx, *given, "-c", str(unit), "-o", str(obj)], check=True
        )
        return obj

    kernels = len(units)
    units = [*units, *(lines / f"{n}.cu" for n in ("support", "blocks", "callbacks"))]
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        objs = list(pool.map(compile_, units))
    objs.append(cuda_provenance.stamp(work, cxx, info))
    dst = out / "callbacks_cuda.so"
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    link = [*build_modules.LINK, "-lpthread", "-ldl", "-lrt"]
    subprocess.run(
        [cxx, *map(str, objs), str(cudart), *link, "-o", str(tmp)], check=True
    )
    subprocess.run([strip, "--strip-unneeded", str(tmp)], check=True)
    os.replace(tmp, dst)
    size = dst.stat().st_size / 2**20
    print(f"{dst.name}: {kernels} kernels, {size:.1f} MiB")


def too_new(library: bytes) -> str:
    """An instruction of Volta and later in kernels written for the oldest cards, which
    nvcc passes on from ``asm`` without a look: the driver refuses the whole file."""
    if b".target sm_60" not in library:
        return ""
    found = re.search(
        rb"\b(?:ld|st|atom)\.(?:relaxed|acquire|release|acq_rel)\b[.\w]*"
        rb"|\bfence\.(?:sc|acq_rel)\b[.\w]*",
        library,
    )
    return found[0].decode() if found else ""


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
    parser.add_argument("--target", help="with --host: macos-arm64 from Linux")
    parser.add_argument(
        "--dx",
        type=lambda v: [int(n) for n in v.split(",")],
        help="for comparison on a card, not shipped: cuFFTDx as the transform, "
        "at these lengths, commas between (lines_dx<the largest>_cuda.so; "
        "without --symbols the zero-filled forms only)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="lines_fast_cuda.so: the FAST kernels with cuFFTDx (needs "
        "`pip install nvidia-mathdx`)",
    )
    parser.add_argument(
        "--callbacks",
        action="store_true",
        help="callbacks_cuda.so: the forms at the image's own size inside cuFFT",
    )
    parser.add_argument("--symbols", default="", help="only these kernels (commas)")
    parser.add_argument(
        "--having", default="", help="with --dx: only forms with these texts (commas)"
    )
    parser.add_argument(
        "--share",
        type=lambda v: tuple(int(n) for n in v.split("/")),
        help="I/N, from 1: only compile the I-th of N shares of the card's units into "
        "MRLANG_OBJECTS, for who links them; several machines at once",
    )
    args = parser.parse_args()
    if args.share:
        if args.host or args.callbacks or args.dx or args.fast or args.emit:
            parser.error("--share is for lines_cuda.so alone")
        if not 1 <= args.share[0] <= args.share[1]:
            parser.error("--share: I/N, with I from 1 to N")
        if not os.environ.get("MRLANG_OBJECTS"):
            parser.error("--share needs a folder in MRLANG_OBJECTS")
    if args.emit:
        args.emit.mkdir(parents=True, exist_ok=True)
        found = (host_units if args.host else emitted)(args.emit.resolve())
        print(f"{len(found)} kernels written to {args.emit}")
        return
    out = args.out or ROOT / "src" / "mrlang" / "_kernels"
    out.mkdir(parents=True, exist_ok=True)
    if args.host:
        host(out, args.units, args.target)
        return
    if args.fast:
        args.dx = FAST_LENGTHS
        args.symbols = ",".join(FAST)
    nvcc = os.environ.get("NVCC", "nvcc")
    cxx = os.environ.get("CXX", "g++")
    strip = os.environ.get("STRIP", "strip")
    toolkit = pathlib.Path(nvcc).resolve().parent.parent
    cudart = next(toolkit.glob("**/libcudart_static.a"))
    lines = ROOT / "runtime" / "cuda" / "lines"
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        only = "corner" if args.dx and not args.symbols else ""
        units = (
            sorted(args.units.glob("*.cu"))
            if args.units
            else emitted(work, only, set(filter(None, args.symbols.split(","))))
        )
        if args.units and args.symbols:
            units = [u for u in units if u.stem in args.symbols.split(",")]
        for text in filter(None, args.having.split(",")):
            units = [u for u in units if text in u.read_text()]

        units = for_cards(units)
        if args.callbacks or args.dx:  # of our own transform as well
            own = (
                '"grid.cuh"',
                '"turns.cuh"',
                '"columns.cuh"',
                '"wavelet.cuh"',
                ACQUIRED,
            )
            own += ('"spokes.cuh"',)
            units = [u for u in units if not any(t in u.read_text() for t in own)]
        if args.fast:
            missing = set(FAST) - {u.stem for u in units}
            if missing:
                sys.exit(f"missing cuFFTDx forms: {', '.join(sorted(missing))}")
        if args.callbacks:
            callbacks(out, units, work)
            return
        if not units:
            sys.exit("no kernels to compile")
        kernels = len(units)
        if not args.dx:
            units = passes_apart(units, work)
        units.append(lines / "support.cu")
        if not args.dx:  # its passes are of our own transform
            units += [lines / f"{n}.cu" for n in OWN]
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
            sizes = " ".join(f"X({n})" for n in args.dx)
            flags += [f"-DMRLANG_LINES_DX={max(args.dx)}"]
            flags += [f"-DMRLANG_LINES_DX_SIZES(X)={sizes}"]
            flags += ["-I", str(mathdx / "include")]
            flags += ["-I", str(cutlass)]
            archs = os.environ.get("MRLANG_LINES_ARCHS", "86 89")
            flags += [f"-DMRLANG_LINES_ARCHS=_{'_'.join(archs.split())}"]
            for a in archs.split():
                flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        else:
            flags += ["-gencode", "arch=compute_60,code=compute_60"]

        info = cuda_provenance.description(
            nvcc,
            cxx,
            cudart,
            [*flags, *([] if args.dx else build_modules.READY)],
            "fast" if args.fast else "dx" if args.dx else "lines",
        )
        # The shared object cache must agree on compiler and implicit flags,
        # including NVCC_PREPEND_FLAGS, even if the command looks unchanged.
        digest = hashlib.sha256(repr(info).encode()).hexdigest()
        flags.append(f"-DMRLANG_CUDA_BUILD_{digest}=1")

        def compile_(given) -> pathlib.Path:
            unit, part = given
            obj = work / f"{unit.stem}.{part}.o"
            # The passes of short transforms alone take the driver 46 s to compile.
            ready = build_modules.READY if unit.parent == lines and not args.dx else []
            alone = [] if part is None else [f"-DMRLANG_PART={part}"]
            run = [nvcc, *flags, *ready, *alone]
            compiled(run, unit, obj, given=lines)
            return obj

        todo = [p for u in units for p in parts(u, args.dx)]
        if args.share:
            todo = todo[args.share[0] - 1 :: args.share[1]]
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            objs = list(pool.map(compile_, todo))
        if args.share:
            print(f"{len(todo)} objects in {os.environ['MRLANG_OBJECTS']}")
            return
        objs.append(cuda_provenance.stamp(work, cxx, info))
        dst = out / (f"lines_dx{max(args.dx)}_cuda.so" if args.dx else "lines_cuda.so")
        if args.fast:
            dst = out / "lines_fast_cuda.so"
            build_modules.mathdx_notices(mathdx, out)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        link = [*build_modules.LINK, "-lpthread", "-ldl", "-lrt"]
        subprocess.run(
            [cxx, *map(str, objs), str(cudart), *link, "-o", str(tmp)], check=True
        )
        subprocess.run([strip, "--strip-unneeded", str(tmp)], check=True)
        if found := too_new(tmp.read_bytes()):
            tmp.unlink()
            sys.exit(f"text for compute_60 holds {found}: every driver refuses it")
        os.replace(tmp, dst)
        _packed.belongs(dst)  # not the older one packed beside it
        size = dst.stat().st_size / 2**20
        print(f"{dst.name}: {kernels} kernels, {size:.1f} MiB")


if __name__ == "__main__":
    main()
