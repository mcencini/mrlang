"""Build only into a new private directory, leaving production kernels alone."""

import argparse
import hashlib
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


def batch_controls(tmp, probe):
    """Apply test-only schedules inside a temporary runtime tree."""
    patch = ROOT / "bench/schedule_cpu_batch.patch"
    lines = Path(tmp) / "runtime/cuda/lines"
    # The zero-context patch is private to this experiment. Refuse drift
    # rather than insert code at an unrelated line in a newer runtime.
    any_cu = lines / "any.cu"
    if (
        hashlib.sha256(any_cu.read_bytes()).hexdigest()
        != "5a7c34483f10d3af8783dbb18dc36a45fd9c96a84c902a720148eb40053a9a73"
    ):
        raise ValueError("review changed CPU lines before running batch controls")
    subprocess.run(["git", "apply", "--unidiff-zero", patch], cwd=tmp, check=True)
    if probe:
        source = any_cu.read_text()
        for site, insert in (
            (
                "const auto ready = [&] { return passed[turn.group]",
                "cpu_waits::Wait observed;",
            ),
            ("std::unique_lock<std::mutex> hold(gate->lock);", "observed.blocked();"),
        ):
            if source.count(site) != 1:
                raise ValueError(f"review changed probe site {site}")
            source = source.replace(site, insert + "\n\t\t\t" + site)
        any_cu.write_text(source)


def admission_controls(tmp):
    """Cross 1/2/all coil owners with multidimensional or axiswise FFT."""
    batch_controls(tmp, False)
    patch = ROOT / "bench/schedule_cpu_admission.patch"
    source = Path(tmp) / "runtime/cuda/lines/any.cu"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "51fd695977e47cff2bfe9ca36a7bc477226183e3607c91c3ea8635eaa5f9aa51"
    ):
        raise ValueError("review changed batch controls before testing admission")
    subprocess.run(["git", "apply", "--unidiff-zero", patch], cwd=tmp, check=True)


def build(dest, compiler, batch=False, clean=False, admission=False):
    if admission and (batch or not clean):
        raise ValueError("use a separate clean admission build")
    base = Path(os.environ["MRLANG_KERNELS"]).resolve(strict=True)
    (name,) = base.glob("lines_cpu_x86-64-v4.so")
    dest.mkdir()
    with TemporaryDirectory() as tmp:
        lines = Path(tmp) / "runtime/cuda/lines"
        shutil.copytree(ROOT / "runtime", Path(tmp) / "runtime")
        header = lines / "lines.cuh"
        if admission:
            admission_controls(tmp)
        elif batch:
            batch_controls(tmp, not clean)
        if not clean:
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
                *(
                    []
                    if clean
                    else [
                        "-include",
                        probe.with_suffix(".h"),
                        "-Wl,--wrap=mrlang_cpu_fft_strided_f32",
                        "-Wl,--wrap=mrlang_take",
                    ]
                ),
                lines / "support.cu",
                lines / "any.cu",
                *([] if clean else [probe]),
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
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    build(args.dest, args.compiler, args.batch, args.clean)
