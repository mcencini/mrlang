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


def library(name: str, out: pathlib.Path, *flags: str) -> ctypes.CDLL:
    """``runtime/cuda/{name}.cu``, or a header there, with everything it exports."""
    file = RUNTIME / "cuda" / (name if "." in name else f"{name}.cu")
    text = file.read_text()
    text, launches = re.subn(
        r"(k_\w+(?:<[^;]*?>)?)\s*<<<(.*?)>>>\((.*?)\);",
        r"launch(\2, [&] { \1(\3); });",
        text,
        flags=re.S,
    )
    assert launches
    # Shared memory of a size that the launch says: one block runs at a time.
    text = re.sub(r"extern (__shared__ .*?)\[\]", r"\1[8192]", text)
    text = text.replace('#include "../', f'#include "{RUNTIME}/')
    source, built = out / f"{name}.cpp", out / f"{name}_on_host.so"
    source.write_text(text)
    how = "-std=c++20 -O2 -fPIC -shared -pthread -w".split()
    if sys.platform == "win32":
        how.append("-static")  # MinGW's runtime DLLs are not on ctypes' path
    subprocess.run(
        [COMPILER, *how, *flags, f"-I{HERE}", source, "-o", built], check=True
    )
    return ctypes.CDLL(str(built))
