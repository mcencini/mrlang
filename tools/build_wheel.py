"""Put built libraries and the Python package together into a platform wheel.

    python tools/build_wheel.py --target macos-arm64 LIBDIR [LIBDIR ...]

LIBDIR are the output directories of tools/build_kernels.py and
tools/build_nufft.py for that target; nothing is taken from the libraries
committed in src/mrlang/_kernels unless that directory is named.  The wheel
lands in dist/.  Needs ``pip install build wheel``.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: The platform tag of each target.  The Linux floor, glibc 2.28, is that of
#: the image the NUFFT modules are built in, and of torch's own wheels.
TAGS = {
    "linux-x86_64": "manylinux_2_28_x86_64",
    "linux-aarch64": "manylinux_2_28_aarch64",
    "macos-arm64": "macosx_11_0_arm64",
    "windows-x86_64": "win_amd64",
}
SUFFIXES = {
    "linux-x86_64": ".so",
    "linux-aarch64": ".so",
    "macos-arm64": ".dylib",
    "windows-x86_64": ".dll",
}


def run(cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def modules() -> tuple[str, ...]:
    """MODULES of tools/build_modules.py, read without importing it: that
    needs PyTorch, and putting a wheel together does not."""
    source = (ROOT / "tools" / "build_modules.py").read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "MODULES":
            # An expression of this repository's own, names and all literals
            # (it may unpack tuples, which literal_eval does not read).
            code = compile(ast.Expression(node.value), "MODULES", "eval")
            return eval(code, {"__builtins__": {}})
    sys.exit("tools/build_modules.py defines no MODULES")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("libdirs", nargs="+", type=pathlib.Path)
    parser.add_argument("--target", choices=sorted(TAGS), required=True)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "dist")
    args = parser.parse_args()
    suffix = SUFFIXES[args.target]

    with tempfile.TemporaryDirectory() as tmp:
        stage = pathlib.Path(tmp)
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy(ROOT / name, stage / name)
        package = stage / "src" / "mrlang"
        shutil.copytree(
            ROOT / "src" / "mrlang",
            package,
            ignore=shutil.ignore_patterns("_kernels", "__pycache__"),
        )
        kernels = package / "_kernels"
        kernels.mkdir()
        for libdir in args.libdirs:
            for path in sorted(libdir.iterdir()):
                # Import libraries (.lib) only serve to link; they stay out.
                if path.suffix == suffix or path.name.startswith("LICENSE"):
                    shutil.copy(path, kernels / path.name)
        # What is compiled in from third_party (DUCC0, BSD-3-Clause, and
        # whatever the modules vendor) ships its notices.
        for notice in sorted((ROOT / "third_party").glob("*/*")):
            if notice.is_file() and any(
                word in notice.name for word in ("LICENSE", "NOTICE", "BSD")
            ):
                name = f"LICENSE.{notice.parent.name}-{notice.name}"
                shutil.copy(notice, kernels / name)
        found = {p.name for p in kernels.glob(f"*{suffix}")}
        # Every module tools/build_modules.py builds must be there too.
        for stem in ("runtime", "kernels", "models", "nufft", "lines", *modules()):
            stem = f"{stem}_cpu_"
            if not any(name.startswith(stem) for name in found):
                sys.exit(f"no {stem}*{suffix} in {', '.join(map(str, args.libdirs))}")

        built = stage / "dist"
        run([sys.executable, "-m", "build", "--wheel", "--outdir", built, stage])
        wheel = next(built.glob("*.whl"))
        run(
            [sys.executable, "-m", "wheel", "tags", "--remove"]
            + ["--platform-tag", TAGS[args.target], wheel]
        )
        args.out.mkdir(parents=True, exist_ok=True)
        for tagged in built.glob("*.whl"):
            shutil.copy(tagged, args.out / tagged.name)
            size = tagged.stat().st_size / 2**20
            print(f"{args.out / tagged.name}: {size:.1f} MiB")


if __name__ == "__main__":
    main()
