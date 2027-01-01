"""The card's hand-written kernels compiled for the CPU, to test them where
there is no card."""

import contextlib
import ctypes
import getpass
import hashlib
import importlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

import pytest
import torch
from mrlang._apply import form

HERE = pathlib.Path(__file__).parent
RUNTIME = HERE.parents[2] / "runtime"
COMPILER = shutil.which("g++")
#: The one that can call a function at every load and store.
COUNTING = shutil.which("clang++") or shutil.which("clang++-18")
#: A process has one copy of an inline variable, that of the first library loaded: a
#: launch of one library would wait with the counters of another.  With g++ by its
#: symbol, on macOS (whose g++ is Clang) by every C++ name that a library shows.
OWN = "-fno-gnu-unique"
if sys.platform == "darwin":
    OWN = "-Wl,-unexported_symbol,__Z*"
#: A block's threads take turns on one of the processor's: much faster than a thread
#: each.  Every other block they go from the last to the first, so that one which reads
#: before all have written is seen.  Elsewhere (no ``ucontext``) each is a thread.
TURNS = sys.platform == "linux"
#: Jumps between stacks are what the fortified longjmp stops.
TURNING = ["-DMRLANG_FIBERS", "-U_FORTIFY_SOURCE"]
#: What a library needs for ctypes to load it: MinGW's runtime DLLs are not on its path.
LOADABLE = ["-static"] if sys.platform == "win32" else []


def build(name: str, out: pathlib.Path):
    """The entry of ``runtime/cuda/{name}.cu``, which takes host memory."""
    return getattr(library(name, out), f"mrlang_cuda_{name}")


def _launched(text: str) -> str:
    text, launches = re.subn(
        r"((?:k_\w+|turned_kernel|there_kernel|back_kernel)(?:<[^;]*?>)?)\s*<<<(.*?)>>>\((.*?)\);",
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
    # They launch too, or say what the threads of a block share.
    headers = (
        "levels.cuh",
        "swept.cuh",
        "lines/turned.cuh",
        "lines/spokes.cuh",
        "on_blocks.h",
        "patches.h",
        "matrices.h",
    )
    for shared in headers:
        header = (RUNTIME / "cuda" / shared).read_text()
        text = text.replace(f'#include "{shared}"', header, 1)
        text = text.replace(f'#include "{shared}"', "")
    text = _launched(text)
    text = _found(text)
    text = text.replace('#include "../', f'#include "{RUNTIME}/')
    text = text.replace('#include "fitted.h"', f'#include "{RUNTIME}/cuda/fitted.h"')
    source, built = out / f"{name}.cpp", out / f"{name}_on_host.so"
    source.write_text(text)
    how = "-std=c++20 -O2 -fPIC -shared -pthread -w".split()
    how += TURNING if TURNS else []
    _compile([COMPILER, OWN, *how, *LOADABLE, *flags, f"-I{HERE}", source], built)
    # Loaded from `out`, so that nobody shares its variables.
    return ctypes.CDLL(str(built))


def _found(text: str) -> str:
    """What `lines/spokes.cuh` includes, from wherever its text is."""
    text = text.replace('#include "../../series.h"', f'#include "{RUNTIME}/series.h"')
    transform = RUNTIME / "cuda" / "lines" / "transform.h"
    return text.replace('#include "transform.h"', f'#include "{transform}"')


def _compile(command: list, built: pathlib.Path) -> None:
    """The solvers take a minute and a dozen test files want them, so what was compiled
    in the last day is kept, by all that the compiler reads after its preprocessor.
    The source comes last."""
    if command[0] is None:
        pytest.skip("no C++ compiler")
    read = subprocess.run([*command, "-E", "-P"], check=True, stdout=subprocess.PIPE)
    how = [str(c) for c in command[:-1] if not str(c).startswith("-I")]
    how = repr(how).encode() + _version(command[0])
    key = hashlib.sha256(how + read.stdout).hexdigest()
    kept = pathlib.Path(tempfile.gettempdir(), f"mrlang-card-on-host-{_user()}")
    kept.mkdir(mode=0o700, exist_ok=True)
    mine = not hasattr(os, "getuid") or kept.stat().st_uid == os.getuid()
    found = kept / f"{key}{built.suffix}"
    if mine and found.exists():
        shutil.copy(found, built)
        return
    subprocess.run([*command, "-o", built], check=True)
    if not mine:
        return
    for old in kept.iterdir():
        with contextlib.suppress(FileNotFoundError):  # another process' part
            if time.time() - old.stat().st_mtime > 86400:
                old.unlink()
    part = kept / f"{key}.{os.getpid()}"
    shutil.copy(built, part)
    os.replace(part, found)  # whole or not at all, for who looks meanwhile


def _version(compiler) -> bytes:
    return subprocess.run([compiler, "--version"], stdout=subprocess.PIPE).stdout


def _user() -> str:
    return str(os.getuid()) if hasattr(os, "getuid") else getpass.getuser()


def build_lines():
    """``tools/build_lines.py``."""
    sys.path.insert(0, str(RUNTIME.parent / "tools"))
    return importlib.import_module("build_lines")


def _in_parts(units: list[pathlib.Path], folder: pathlib.Path) -> list[pathlib.Path]:
    """The files that the library is compiled of: the passes of the units apart from
    them, and each in its parts."""
    build, files = build_lines(), []
    for unit, k in (
        part for u in build.passes_apart(units, folder) for part in build.parts(u, None)
    ):
        files.append(folder / f"{unit.stem}.{k}.cu")
        files[-1].write_text(f'#define MRLANG_PART {k}\n#include "{unit.name}"\n')
    return files


def emitted(op, folder: pathlib.Path) -> tuple[pathlib.Path, list]:
    """The unit that ``mri-emit-lines`` writes for ``op`` on a card, its kernel named
    ``k``, and the weights it takes."""
    opt = RUNTIME.parent / "build" / "compiler" / "mrlang-opt"
    if not opt.exists():
        pytest.skip("needs the compiler (build/compiler/mrlang-opt)")
    text, weights = form(op, device=torch.device("cuda"), dtype=torch.complex64)
    source, unit = folder / "k.mlir", folder / "k.cu"
    source.write_text(text.replace("@mrlang_kernel(", "@k("))
    how = f"builtin.module(func.func(mri-emit-lines{{output={unit}}}))"
    run = [opt, source, f"--pass-pipeline={how}", "-o", "/dev/null"]
    subprocess.run([str(a) for a in run], check=True)
    assert unit.exists(), "the pass did not take this product"
    return unit, weights


def spokes(text: str, folder: pathlib.Path):
    """The kernel with the model ``text`` inside (``mri-emit-spokes``), in parts."""
    opt = RUNTIME.parent / "build" / "compiler" / "mrlang-opt"
    if not opt.exists():
        pytest.skip("needs the compiler (build/compiler/mrlang-opt)")
    source, unit = folder / "k.mlir", folder / "k.cu"
    source.write_text(text.replace("@mrlang_kernel(", "@k("))
    passes = ["--canonicalize", "--mri-lower-to-linalg", "--mri-share-places"]
    run = [opt, source, *passes, f"--mri-emit-spokes=output={unit}", "-o", "/dev/null"]
    subprocess.run([str(a) for a in run], check=True)
    entry = lines(folder, unit, parts=True, shared=False).k
    entry.argtypes, entry.restype = [ctypes.c_void_p] * 6, ctypes.c_int64
    return entry


def lines(
    out: pathlib.Path,
    *units: pathlib.Path,
    define=(),
    counted=False,
    parts=False,
    fibers=TURNS,
    shared=True,
    guarded=False,
) -> ctypes.CDLL:
    """What generated line kernels share (``runtime/cuda/lines/support.cu``) and
    the ``units`` of ``mri-emit-lines``.  ``counted``: with clang, every load and store
    of the card's memory added up (count.cpp).  ``parts``: the units compiled in parts,
    as tools/build_lines.py does.  ``shared``: with what most of them call.  ``fibers``:
    a block's threads take turns (``TURNS``).
    ``guarded``: a block's memory begins as nan, and a write past what the launch asked
    for stops the program."""
    folder = out / "lines"
    folder.mkdir(exist_ok=True)
    shutil.copy(RUNTIME / "cuda" / "fitted.h", out)
    for file in (*(RUNTIME / "cuda" / "lines").glob("*.*"), *units):
        text = re.sub(
            r"(\w+_kernel(?:<[^;<>]*>)?)<<<(.*?)>>>\((.*?)\);",
            r"launch_grid(\2, [&] { \1(\3); });",
            file.read_text().replace('"../../series.h"', f'"{RUNTIME}/series.h"'),
            flags=re.S,
        )
        # One block runs at a time; 99 KiB is the most one may hold (cube.cuh).
        if guarded:
            block = r"extern (__shared__ .*?char smem)\[\];"
            text = re.sub(block, r"\1[CARD_ROOM]; card_begins(smem);", text)
        text = re.sub(r"extern (__shared__ .*?)\[\]", r"\1[101376]", text)
        (folder / file.name).write_text(text)
    levels = (RUNTIME / "cuda" / "levels.cuh").read_text()
    levels = _launched(levels.replace('"../', f'"{RUNTIME}/'))
    (out / "levels.cuh").write_text(levels)
    built = out / "lines_on_host.so"
    units = [folder / u.name for u in units]
    common = "support", "blocks", "fold", "wavelet", "grid", "half_made", "acquired"
    sources = [folder / f"{name}.cu" for name in common if shared]
    sources += _in_parts(units, folder) if parts else units
    how = "-std=c++20 -O2 -fPIC -pthread -w".split()
    how += [
        f"-I{HERE}",
        f"-I{folder}",
        f"-I{RUNTIME / 'cuda' / 'lines'}",
        "-include",
        str(HERE / "cuda_lines.h"),
    ]
    how += [f"-D{name}" for name in define]
    how += ["-DMRLANG_GUARDED"] if guarded else []
    how += TURNING if fibers else []
    compiler, objects = COMPILER, []
    if not counted:
        how.append(OWN)
    else:
        compiler = COUNTING
        counter = out / "count.o"
        objects.append(counter)
        plain = [compiler, "-std=c++20", "-O2", "-fPIC", "-c", HERE / "count.cpp"]
        subprocess.run([*plain, "-o", counter], check=True)
        how.append("-DMRLANG_COUNTED")
        how.append("-fsanitize-coverage=func,trace-loads,trace-stores")
    for source in sources:  # most are the same from one test to the next
        objects.append(folder / f"{source.stem}.o")
        _compile([compiler, *how, "-c", "-x", "c++", source], objects[-1])
    link = [compiler, "-shared", "-pthread", *LOADABLE, *how[-1:], *objects]
    subprocess.run([*link, "-o", built], check=True)
    return ctypes.CDLL(str(built))


def for_processor(out: pathlib.Path, *names: str) -> ctypes.CDLL:
    """``runtime/cuda/lines/{name}.cu`` as tools/build_lines.py compiles them for a
    processor: they call the runtime library's transform and threads."""
    from mrlang import _runtime

    lines, built = RUNTIME / "cuda" / "lines", out / "lines_cpu.so"
    how = "-O2 -std=c++17 -fPIC -w -fopenmp-simd -DMRLANG_LINES_LIBRARY".split()
    how.append("-D_USE_MATH_DEFINES")  # M_PI, which MinGW's C++17 leaves out
    objects = []
    for name in ("support", *names):
        objects.append(out / f"{name}.o")
        source = lines / f"{name}.cu"
        _compile([COMPILER, *how, f"-I{lines}", "-c", "-x", "c++", source], objects[-1])
    link = [COMPILER, "-shared", OWN, *LOADABLE]
    if sys.platform == "darwin":  # its linker asks for every symbol (build_lines.py)
        link.append("-Wl,-undefined,dynamic_lookup")
    called = _runtime.runtime("cpu")
    if sys.platform == "win32":  # and so does this one's, which reads them off a DLL
        objects.append(called._name)
    subprocess.run([*link, *objects, "-o", built], check=True)
    return ctypes.CDLL(str(built))
