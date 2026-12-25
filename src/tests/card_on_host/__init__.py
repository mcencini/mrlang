"""The card's hand-written kernels compiled for the CPU, to test them where
there is no card."""

import ctypes
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
RUNTIME = HERE.parents[2] / "runtime"
COMPILER = shutil.which("g++")


def build(name: str, out: pathlib.Path):
    """The entry of ``runtime/cuda/{name}.cu``, which takes host memory."""
    return getattr(library(name, out), f"mrlang_cuda_{name}")


def _launched(text: str) -> str:
    text, launches = re.subn(
        r"(k_\w+(?:<[^;]*?>)?)\s*<<<(.*?)>>>\((.*?)\);",
        r"launch(\2, [&] { \1(\3); });",
        text,
        flags=re.S,
    )
    assert launches
    # Shared memory of a size that the launch says: one block runs at a time.
    text = re.sub(r"extern (__shared__ .*?char.*?)\[\]", r"\1[1 << 18]", text)
    return re.sub(r"extern (__shared__ .*?)\[\]", r"\1[8192]", text)


def library(name: str, out: pathlib.Path, *flags: str) -> ctypes.CDLL:
    """``runtime/cuda/{name}.cu``, or a header there, with everything it exports."""
    file = RUNTIME / "cuda" / (name if "." in name else f"{name}.cu")
    text = file.read_text()
    shared = RUNTIME / "cuda" / "levels.cuh"  # it launches too
    text = text.replace('#include "levels.cuh"', shared.read_text())
    text = _launched(text)
    text = text.replace('#include "../', f'#include "{RUNTIME}/')
    text = text.replace('#include "fitted.h"', f'#include "{RUNTIME}/cuda/fitted.h"')
    source, built = out / f"{name}.cpp", out / f"{name}_on_host.so"
    source.write_text(text)
    how = "-std=c++20 -O2 -fPIC -shared -pthread -w".split()
    if sys.platform == "win32":
        how.append("-static")  # MinGW's runtime DLLs are not on ctypes' path
    subprocess.run(
        [COMPILER, *how, *flags, f"-I{HERE}", source, "-o", built], check=True
    )
    return ctypes.CDLL(str(built))


def lines(out: pathlib.Path, *units: pathlib.Path) -> ctypes.CDLL:
    """What generated line kernels share (``runtime/cuda/lines/support.cu``) and
    the ``units`` of ``mri-emit-lines``, a block's threads as threads."""
    folder = out / "lines"
    folder.mkdir(exist_ok=True)
    shutil.copy(RUNTIME / "cuda" / "fitted.h", out)
    for file in (*(RUNTIME / "cuda" / "lines").glob("*.*"), *units):
        text = re.sub(
            r"(\w+_kernel<[^;<>]*>)<<<(.*?)>>>\((.*?)\);",
            r"launch_grid(\2, [&] { \1(\3); });",
            file.read_text(),
            flags=re.S,
        )
        # One block runs at a time; 48 KiB is what one may hold (lines.cuh).
        text = re.sub(r"extern (__shared__ .*?)\[\]", r"\1[49152]", text)
        (folder / file.name).write_text(text)
    levels = (RUNTIME / "cuda" / "levels.cuh").read_text()
    levels = _launched(levels.replace('"../', f'"{RUNTIME}/'))
    (out / "levels.cuh").write_text(levels)
    built = out / "lines_on_host.so"
    sources = [
        folder / "support.cu",
        folder / "blocks.cu",
        folder / "wavelet.cu",
        *(folder / u.name for u in units),
    ]
    how = "-std=c++20 -O2 -fPIC -shared -pthread -w".split()
    how += [f"-I{HERE}", f"-I{folder}", "-include", str(HERE / "cuda_lines.h")]
    subprocess.run([COMPILER, *how, "-x", "c++", *sources, "-o", built], check=True)
    return ctypes.CDLL(str(built))
