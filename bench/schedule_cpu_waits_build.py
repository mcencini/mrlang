"""Build only into a new private directory, leaving production kernels alone."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def instrument(source):
    edits = (
        (
            "struct Run { F& f; const std::vector<const char*>* here;",
            "cpu_waits::Span region(false);\n\t",
        ),
        ("run.f((size_t)begin, (size_t)end);", "cpu_waits::Span work(true);\n\t\t"),
        (
            "for (unsigned tries = 0; turns->passed[group]",
            "cpu_waits::Wait observed;\n\t\t",
        ),
        (
            "if (turns->stop.load(std::memory_order_relaxed))",
            "if (tries == 0) observed.blocked();\n\t\t\t",
        ),
    )
    for site, insert in edits:
        if source.count(site) != 1:
            raise ValueError(f"review changed probe site {site}")
        source = source.replace(site, insert + site)
    return source


def build(dest, compiler):
    base = Path(os.environ["MRLANG_KERNELS"]).resolve(strict=True)
    (name,) = base.glob("lines_cpu_x86-64-v4.so")
    dest.mkdir()
    with TemporaryDirectory() as tmp:
        lines = Path(tmp) / "runtime/cuda/lines"
        shutil.copytree(ROOT / "runtime", Path(tmp) / "runtime")
        header = lines / "lines.cuh"
        header.write_text(instrument(header.read_text()))
        probe = ROOT / "bench/schedule_cpu_waits.cpp"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O3",
                "-march=x86-64-v4",
                "-DMRLANG_LINES_LIBRARY",
                "-ffp-contract=fast",
                "-fno-math-errno",
                "-Wno-psabi",
                "-fopenmp-simd",
                "-fPIC",
                "-shared",
                "-s",
                "-x",
                "c++",
                "-include",
                probe.with_suffix(".h"),
                "-Wl,--wrap=mrlang_cpu_fft_strided_f32",
                "-Wl,--wrap=mrlang_take",
                lines / "support.cu",
                lines / "any.cu",
                probe,
                "-o",
                dest / name.name,
            ],
            check=True,
        )
    for lib in base.glob("*.so"):
        if not lib.name.startswith("lines_cpu_"):
            (dest / lib.name).symlink_to(lib)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--compiler", choices=("g++", "clang++"), required=True)
    args = parser.parse_args()
    build(args.dest, args.compiler)
