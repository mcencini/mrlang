"""The card's hand-written kernels compiled for the CPU, to test them where
there is no card."""

import ctypes
import pathlib
import re
import shutil
import subprocess

HERE = pathlib.Path(__file__).parent
RUNTIME = HERE.parents[2] / "runtime"
COMPILER = shutil.which("g++")


def build(name: str, out: pathlib.Path):
    """The entry of ``runtime/cuda/{name}.cu``, which takes host memory."""
    text = (RUNTIME / "cuda" / f"{name}.cu").read_text()
    text, launches = re.subn(
        r"(k_\w+(?:<[^;]*?>)?)<<<(.*?)>>>\((.*?)\);",
        r"launch(\2, [&] { \1(\3); });",
        text,
    )
    assert launches
    text = text.replace('#include "../', f'#include "{RUNTIME}/')
    source, library = out / f"{name}.cpp", out / f"{name}_on_host.so"
    source.write_text(text)
    flags = "-std=c++20 -O2 -fPIC -shared -pthread -w".split()
    subprocess.run([COMPILER, *flags, f"-I{HERE}", source, "-o", library], check=True)
    return getattr(ctypes.CDLL(str(library)), f"mrlang_cuda_{name}")
