"""Build rewrite_cpu, the compiler's rules for the products a user writes
(compiler/lib/Rewriter): MLIR's rewriter and mrlang's rules, no code generation.

    python tools/build_rewriter.py --mlir PREFIX [output directory]

PREFIX holds MLIR 18 as static libraries that ask for nothing of the system: the
wheels promise glibc 2.28, and Ubuntu's need 2.38 and libtinfo.  conda-forge's
do, with the compiler and the old glibc from the same place:

    micromamba create -p PREFIX -c conda-forge mlir=18.1.8 llvmdev=18.1.8 \\
        zlib cmake ninja gxx_linux-64=13 sysroot_linux-64=2.28

(linux-aarch64 in place of linux-64 on ARM.)  On macOS and Windows without the
compiler and the sysroot: Apple's and Visual Studio's are taken.

One library serves all instruction levels.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mlir", type=pathlib.Path, required=True, metavar="PREFIX")
    parser.add_argument(
        "out", nargs="?", type=pathlib.Path, default=ROOT / "src/mrlang/_kernels"
    )
    args = parser.parse_args()
    prefix = args.mlir.resolve()
    if sys.platform == "win32":  # where conda puts what is not Python
        prefix = prefix / "Library"

    found = list((prefix / "bin").glob("*-conda-linux-gnu-c++"))
    environ = dict(os.environ, PATH=f"{prefix / 'bin'}{os.pathsep}{os.environ['PATH']}")
    # Visual Studio's generator finds its own compiler; it knows no build type.
    how = [] if sys.platform == "win32" else ["-G", "Ninja"]
    if sys.platform == "darwin":
        how += ["-DCMAKE_OSX_DEPLOYMENT_TARGET=11.0"]
    if found:
        environ["CXX"] = str(found[0])
        environ["CC"] = str(found[0]).removesuffix("c++") + "cc"
    with tempfile.TemporaryDirectory() as build:
        for command in (
            ["cmake", *how, "-S", ROOT / "compiler", "-B", build]
            + ["-DMRLANG_REWRITER_ONLY=ON", "-DCMAKE_BUILD_TYPE=Release"]
            + [f"-DCMAKE_PREFIX_PATH={prefix}"]
            + [f"-DMLIR_DIR={prefix / 'lib/cmake/mlir'}"],
            ["cmake", "--build", build, "--config", "Release"]
            + ["--target", "mrlang_rewrite"],
        ):
            subprocess.run([str(c) for c in command], env=environ, check=True)
        kinds = {".so", ".dylib", ".dll"}
        (made,) = (
            p
            for p in pathlib.Path(build).glob("lib/Rewriter/**/rewrite_cpu.*")
            if p.suffix in kinds
        )
        args.out.mkdir(parents=True, exist_ok=True)
        # Not in place: a process that has the old one loaded would run into it.
        part = args.out / f"{made.name}.{os.getpid()}.tmp"
        shutil.copy(made, part)
        os.replace(part, args.out / made.name)
    print(f"{args.out / made.name}: {(args.out / made.name).stat().st_size} bytes")


if __name__ == "__main__":
    main()
