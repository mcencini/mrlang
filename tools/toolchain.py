"""What the build scripts of the compiled modules share: how to compile C++
that uses OpenMP for each target.

A module binds to the OpenMP runtime PyTorch already has in the process and is
linked without one.  Linux modules are built natively with GCC.  Windows
modules are built natively with the clang of MSYS2's CLANG64 environment, and
the macOS ones from x86-64 Linux with zig (``pip install ziglang``) and the
``omp.h`` of ``libomp-18-dev``.  Both bind through a stub naming the entry
points PyTorch's runtime exports (runtime/compat/libiomp5md.def); this is
bartorch's arrangement (cmake/openmp.cmake).
"""

from __future__ import annotations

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

__all__ = ["FOREIGN", "ROOT", "TARGETS", "_level_flags", "host_target", "run"]
__all__ += ["Target", "python_stub", "toolchain"]

#: Targets whose OpenMP runtime is LLVM's or Intel's, reached through a stub.
FOREIGN = ("macos-arm64", "windows-x86_64")
OMP_DEF = ROOT / "runtime" / "compat" / "libiomp5md.def"


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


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


def python_stub(target: Target, work: pathlib.Path) -> list:
    """What to link an extension against: python3.dll on Windows, which has
    the stable ABI; elsewhere the running Python's own symbols."""
    if target.name == "macos-arm64":
        return ["-Wl,-undefined,dynamic_lookup"]
    work.mkdir(parents=True, exist_ok=True)
    source, lib = ROOT / "runtime" / "python" / "python3.def", work / "python3.dll.a"
    run(
        [os.environ.get("DLLTOOL", "llvm-dlltool"), "-m", "i386:x86-64"]
        + ["-d", source, "-l", lib, "-D", "python3.dll"]
    )
    return [lib]


def toolchain(target: Target, work: pathlib.Path):
    """For a target in FOREIGN: its tools (cc, c++, ar, ranlib), the flags that
    turn OpenMP on, the link flags and the runtime stub to link."""
    if target.name == "macos-arm64":
        tools = zig_wrappers(work / "bin", target)
        omp = f"-fopenmp -I{openmp_header(work).as_posix()}"
        # Where torch keeps its libomp, seen from mrlang/_kernels.
        link = ["-Wl,-rpath,@loader_path/../../torch/lib"]
    else:
        if target != host_target():
            sys.exit(f"the {target.name} modules are built on that platform")
        names = {"cc": "clang", "c++": "clang++", "ar": "llvm-ar"}
        names["ranlib"] = "llvm-ranlib"
        tools = {k: pathlib.Path(shutil.which(v) or v) for k, v in names.items()}
        omp = "-fopenmp"
        # The C++ runtime goes inside: the wheel brings no DLL besides ours.
        link = ["-static"]
    return tools, omp, link, openmp_stub(target, work)
