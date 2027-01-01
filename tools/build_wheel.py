"""Put built libraries and the Python package together into a platform wheel.

    python tools/build_wheel.py --target macos-arm64 LIBDIR [LIBDIR ...]

LIBDIR are the output directories of tools/build_kernels.py and
tools/build_nufft.py for that target; nothing is taken from src/mrlang/_kernels
unless that directory is named.  The wheel lands in dist/.
Needs ``pip install build wheel``.

Where LIBDIR hold libraries for NVIDIA cards (``*_cuda.so``), they go into a
second wheel, mrlang-cuda (src/cuda/), which ``mrlang[cuda]`` installs, and the
generated kernels into a third, mrlang-cuda-lines (src/cuda_lines/), which
that brings: one wheel with everything is larger than PyPI takes.  A library of more
than half that goes in packed (mrlang/_packed.py): its kernels repeat each other over
longer distances than a wheel's own compression sees.
"""

from __future__ import annotations

import argparse
import ast
import lzma
import pathlib
import re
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


#: What PyPI takes in one file unless a project is granted more.
LIMIT = 100_000_000

#: A library over this goes in as ``.xz``, which finds what its kernels repeat:
#: a third to a tenth of what the wheel's own packing leaves.
LARGE = 16 << 20

#: The kernels repeat each other's code, but tens of megabytes apart: xz looks back 128
#: MiB in place of its usual 8.  Unpacking holds as much for a moment.
FAR = [{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 128 << 20}]

#: The packages of the libraries for NVIDIA cards, in src/, and what those of the
#: second are called.
CARDS = "cuda", "cuda_lines"
SECOND = "lines_", "callbacks_", "kernels_"


def pack(library: pathlib.Path, folder: pathlib.Path) -> pathlib.Path:
    """``library`` as ``.xz`` in ``folder``."""
    packed = folder / f"{library.name}.xz"
    opened = library.open("rb"), lzma.open(packed, "wb", filters=FAR)
    with opened[0] as source, opened[1] as target:
        shutil.copyfileobj(source, target, 1 << 20)
    return packed


def put(library: pathlib.Path, folder: pathlib.Path) -> None:
    """``library`` into ``folder``, packed where it is large."""
    if library.stat().st_size <= LARGE:
        shutil.copy(library, folder / library.name)
    else:
        pack(library, folder)


def version(project: pathlib.Path) -> str:
    return re.search(r'^version = "(.+)"$', project.read_text(), re.M).group(1)


def build(stage: pathlib.Path, target: str, out: pathlib.Path) -> None:
    """The wheel of the project in `stage`, tagged for `target`, into `out`."""
    built = stage / "dist"
    run([sys.executable, "-m", "build", "--wheel", "--outdir", built, stage])
    wheel = next(built.glob("*.whl"))
    run(
        [sys.executable, "-m", "wheel", "tags", "--remove"]
        + ["--platform-tag", TAGS[target], wheel]
    )
    out.mkdir(parents=True, exist_ok=True)
    for tagged in built.glob("*.whl"):
        shutil.copy(tagged, out / tagged.name)
        size = tagged.stat().st_size
        print(f"{out / tagged.name}: {size / 2**20:.1f} MiB")
        if size >= LIMIT:
            sys.exit(f"{tagged.name} is {size} bytes, over PyPI's {LIMIT}")


def run(cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def modules() -> tuple[str, ...]:
    """MODULES of tools/build_modules.py, read without importing it: that needs PyTorch,
    and putting a wheel together does not."""
    source = (ROOT / "tools" / "build_modules.py").read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "MODULES":
            # An expression of this repository's own, names and all literals
            # (it may unpack tuples, which literal_eval does not read).
            code = compile(ast.Expression(node.value), "MODULES", "eval")
            return tuple(eval(code, {"__builtins__": {}}))
    sys.exit("tools/build_modules.py defines no MODULES")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("libdirs", nargs="+", type=pathlib.Path)
    parser.add_argument("--target", choices=sorted(TAGS), required=True)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "dist")
    args = parser.parse_args()
    suffix = SUFFIXES[args.target]

    ours = version(ROOT / "pyproject.toml")
    pin = f'"mrlang-cuda=={ours};'
    theirs = [ROOT / "src" / name / "pyproject.toml" for name in CARDS]
    if (
        any(version(p) != ours for p in theirs)
        or pin not in (ROOT / "pyproject.toml").read_text()
        or f'"mrlang-cuda-lines=={ours}"' not in theirs[0].read_text()
    ):
        sys.exit("mrlang, its cuda extra and the cuda packages must have one version")

    with tempfile.TemporaryDirectory() as tmp:
        stage = pathlib.Path(tmp) / "mrlang"
        stage.mkdir()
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
        cards = []
        for name in CARDS:
            stage_of = pathlib.Path(tmp) / name
            shutil.copytree(
                ROOT / "src" / name,
                stage_of,
                ignore=shutil.ignore_patterns("_kernels", "__pycache__"),
            )
            shutil.copy(ROOT / "LICENSE", stage_of / "LICENSE")
            cards.append(stage_of / f"mrlang_{name}" / "_kernels")
            cards[-1].mkdir()
        notices = []
        for libdir in args.libdirs:
            for path in sorted(libdir.iterdir()):
                # Import libraries (.lib) only serve to link; they stay out.
                packed = path.with_name(path.name + ".xz").is_file()
                if path.name.endswith("_cuda.so") and not packed:
                    folder = cards[path.name.startswith(SECOND)]
                    put(path, folder)
                elif path.name.endswith("_cuda.so.xz"):  # of a checkout
                    # Always the packed one: a library beside it may be older.
                    shutil.copy(path, cards[path.name.startswith(SECOND)] / path.name)
                elif path.name.endswith(f"{suffix}.xz"):
                    # CPU artifacts may already be packed too. An unpacked
                    # cache beside them may be stale and is skipped below.
                    shutil.copy(path, kernels / path.name)
                elif path.suffix == suffix and not packed:
                    put(path, kernels)
                elif path.name.startswith("LICENSE"):
                    notices.append(path)
        with_cards = [c for c in cards if any(c.iterdir())]
        # The libraries' own notices are of what is in the card's (MathDx).
        for path in notices:
            for folder in with_cards or [kernels]:
                shutil.copy(path, folder / path.name)
        # What is compiled in from third_party (DUCC0, BSD-3-Clause, and
        # whatever the modules vendor) ships its notices.
        for notice in sorted((ROOT / "third_party").glob("*/*")):
            if notice.is_file() and any(
                word in notice.name for word in ("LICENSE", "NOTICE", "BSD")
            ):
                name = f"LICENSE.{notice.parent.name}-{notice.name}"
                for folder in (kernels, *with_cards):
                    shutil.copy(notice, folder / name)
        found = {p.name.removesuffix(".xz") for p in kernels.glob(f"*{suffix}*")}
        # Every module tools/build_modules.py builds must be there too.
        for stem in ("runtime", "kernels", "models", "nufft", "lines", *modules()):
            stem = f"{stem}_cpu_"
            if not any(name.startswith(stem) for name in found):
                sys.exit(f"no {stem}*{suffix} in {', '.join(map(str, args.libdirs))}")
        # tools/build_rewriter.py: one for all levels.
        if f"rewrite_cpu{suffix}" not in found:
            sys.exit(f"no rewrite_cpu{suffix} in {', '.join(map(str, args.libdirs))}")

        build(stage, args.target, args.out)
        for folder in with_cards:
            build(folder.parent.parent, args.target, args.out)


if __name__ == "__main__":
    main()
