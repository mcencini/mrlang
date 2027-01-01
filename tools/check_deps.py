"""Fail if a wheel loads any library that neither the operating system nor
PyTorch's pip packages provide: installing mrlang must take nothing but pip.

    python tools/check_deps.py dist/*.whl

Needs llvm-readobj and llvm-objdump (LLVM 18); reads wheels of any platform.
Libraries opened at run time are not visible here; docs/design/packaging.md
lists them.
"""

from __future__ import annotations

import fnmatch
import lzma
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

#: Per platform tag: what a library in the wheel may name as a dependency.
ALLOWED = {
    # glibc itself.  OpenMP is torch's, bound at run time; libstdc++ is inside.
    "manylinux": [
        "libc.so.6",
        "libgcc_s.so.1",  # manylinux system exception unwinder across native modules
        "libm.so.6",
        "libdl.so.2",
        "librt.so.1",
        "libpthread.so.0",
        "ld-linux-*.so.*",
    ],
    "macosx": [
        "/usr/lib/libSystem.B.dylib",  # the OS, and its C++ library
        "/usr/lib/libc++.1.dylib",
        "@rpath/libomp.dylib",  # torch
    ],
    "win": [
        "KERNEL32.dll",
        "ADVAPI32.dll",  # part of Windows as well; LLVM asks it for random numbers
        "api-ms-win-crt-*.dll",  # the Universal C Runtime, part of Windows
        "libiomp5md.dll",  # torch
        # The Visual C++ runtime, which torch's own libraries need.
        "[Mm][Ss][Vv][Cc][Pp]140.dll",
        "[Vv][Cc][Rr][Uu][Nn][Tt][Ii][Mm][Ee]140*.dll",
        "python3.dll",  # Python: the stable ABI, for calls from it
        "runtime_cpu_*.dll",  # this wheel
    ],
}


def tool(name: str) -> str:
    found = shutil.which(name + "-18") or shutil.which(name)
    if not found:
        sys.exit(f"{name} (LLVM 18) not found")
    return found


def output(*cmd) -> str:
    return subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True, check=True
    ).stdout


def needed(path: pathlib.Path) -> set[str]:
    text = output(tool("llvm-readobj"), "--needed-libs", path)
    block = text.partition("NeededLibraries [")[2].partition("]")[0]
    names = {line.strip() for line in block.splitlines() if line.strip()}
    if path.suffix == ".dylib":  # a Mach-O library lists its own name too
        own = output(tool("llvm-objdump"), "--macho", "--dylib-id", path)
        names -= {line.strip() for line in own.splitlines()}
    return names


def check(wheel: pathlib.Path) -> bool:
    platform = next((p for p in ALLOWED if f"-{p}" in wheel.name), None)
    if platform is None:
        sys.exit(f"{wheel.name}: unknown platform")
    found: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(tmp)
        for packed in pathlib.Path(tmp).rglob("*.xz"):  # mrlang/_packed.py
            packed.with_suffix("").write_bytes(lzma.decompress(packed.read_bytes()))
        libraries = [
            p
            for p in pathlib.Path(tmp).rglob("*")
            if p.suffix in (".so", ".dylib", ".dll")
        ]
        if not libraries:
            sys.exit(f"{wheel.name}: no libraries")
        for library in libraries:
            for name in needed(library):
                found.setdefault(name, []).append(library.name)
    ok = True
    print(f"{wheel.name}: {len(libraries)} libraries")
    for name in sorted(found):
        allowed = any(fnmatch.fnmatch(name, pattern) for pattern in ALLOWED[platform])
        ok &= allowed
        note = "" if allowed else f"  <- NOT ALLOWED, needed by {found[name]}"
        print(f"  {name}{note}")
    return ok


def main() -> None:
    results = [check(pathlib.Path(p)) for p in sys.argv[1:]]
    if not results or not all(results):
        sys.exit("a wheel needs something pip does not bring")


if __name__ == "__main__":
    main()
