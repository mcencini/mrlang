"""Which library CPU FFTs run on: the fastest one the process can reach.

Nothing beyond pip is needed.  A library is used where PyTorch or another
package has brought it, by asking it for its entry points (adapted from
bartorch, ``src/bartorch/_backend.py``); nothing is linked.

Intel processors
    oneMKL: the copy inside PyTorch (``torch``; x86-64 Linux, where
    ``libtorch_cpu.so`` exports it), or else an installed ``mkl`` package.
Everything else, and Intel without oneMKL
    DUCC0 (``built-in``), compiled into the runtime.  On AMD (EPYC 9V74) it
    was faster than oneMKL, on Arm (Neoverse N2) than FFTW and ``torch.fft``,
    and on an Apple M1 level with Accelerate (``tests/bench_fft.py``).

Lengths with a prime factor from 17 to 127 (248, 310, 496, 620, 708 of EPI) have
passes of the runtime's own (``PrimePlan`` in ``runtime/cpu/fft.cpp``) wherever
several lines go side by side: 5 to 8 ns an entry there and back on one core with
AVX-512, where oneMKL takes 9 to 23 (``tests/bench_fft.py`` has the others).

``MRLANG_FFT_LIBRARY`` or ``mr.fft_library`` choose another: ``torch``,
``mkl``, ``accelerate`` (macOS 12), ``pyfftw`` (the FFTW in that wheel),
``built-in``, or the path of a library with DFTI's or FFTW3's interface, such
as Arm Performance Libraries or AMD's AOCL.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import pathlib
import sys
import sysconfig

_DFTI = (
    "DftiCreateDescriptor_s_md",
    "DftiCreateDescriptor_d_md",
    "DftiSetValue",
    "DftiCommitDescriptor",
    "DftiComputeForward",
    "DftiComputeBackward",
    "DftiFreeDescriptor",
)
_FFTW = tuple(
    f"{prefix}_{name}"
    for prefix in ("fftwf", "fftw")
    for name in ("plan_guru64_dft", "execute_dft", "destroy_plan")
)
_ACCELERATE = tuple(
    f"vDSP_DFT_Interleaved_{name}{precision}"
    for precision in ("", "D")
    for name in ("CreateSetup", "Execute", "DestroySetup")
)
_ACCELERATE_PATH = "/System/Library/Frameworks/Accelerate.framework/Accelerate"

_keep: list[ctypes.CDLL] = []  # what the runtime holds entry points of
_chosen = "built-in"


def _entries(lib: ctypes.CDLL, names: tuple[str, ...]):
    """The addresses of all of these functions, or None if one is missing."""
    try:
        found = [ctypes.cast(getattr(lib, n), ctypes.c_void_p) for n in names]
    except AttributeError:
        return None
    return (ctypes.c_void_p * len(names))(*found)


def _torch_library() -> str | None:
    import torch

    name = {"darwin": "libtorch_cpu.dylib", "win32": "torch_cpu.dll"}.get(
        sys.platform, "libtorch_cpu.so"
    )
    path = pathlib.Path(torch.__file__).resolve().parent / "lib" / name
    return str(path) if path.exists() else None


def _mkl_library() -> str | None:
    """An ``mkl`` package of this environment, which installs its libraries
    under the prefix rather than beside a Python package."""
    names = ("libmkl_rt.so.3", "libmkl_rt.so.2", "mkl_rt.3.dll", "mkl_rt.2.dll")
    for root in dict.fromkeys((sys.prefix, sysconfig.get_paths()["data"])):
        for sub in ("lib", "Library/bin"):
            for name in names:
                path = pathlib.Path(root) / sub / name
                if path.exists():
                    return str(path)
    return None


def _try(runtime: ctypes.CDLL, path: str | None, interfaces) -> bool:
    if path is None:
        return False
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return False
    for interface, names in interfaces:
        entries = _entries(lib, names)
        if entries is not None:
            _keep.append(lib)
            return runtime.mrlang_cpu_fft_use(interface.encode(), entries) == 0
    return False


def _pyfftw_libraries() -> tuple[str, str] | None:
    """The FFTW inside an installed ``pyfftw`` wheel: single, double."""
    spec = importlib.util.find_spec("pyfftw")
    if spec is None or not spec.submodule_search_locations:
        return None
    package = pathlib.Path(spec.submodule_search_locations[0])
    for folder in (package.with_name("pyfftw.libs"), package / ".dylibs", package):
        found = [
            [p for p in sorted(folder.glob(f"*{stem}[-.]*")) if p.suffix != ".h"]
            for stem in ("fftw3f", "fftw3")
        ]
        if all(found):
            return str(found[0][0]), str(found[1][0])
    return None


def _pair(runtime: ctypes.CDLL, paths: tuple[str, str] | None) -> bool:
    """FFTW itself: single and double precision are two libraries."""
    if paths is None:
        return False
    libs = [ctypes.CDLL(p) for p in paths]
    halves = [_entries(libs[0], _FFTW[:3]), _entries(libs[1], _FFTW[3:])]
    if None in halves:
        return False
    _keep.extend(libs)
    entries = (ctypes.c_void_p * 6)(*halves[0], *halves[1])
    return runtime.mrlang_cpu_fft_use(b"fftw", entries) == 0


def _install(runtime: ctypes.CDLL, name: str) -> bool:
    if name == "built-in":
        return runtime.mrlang_cpu_fft_use(b"built-in", None) == 0
    if name == "torch":
        return _try(runtime, _torch_library(), [("dfti", _DFTI)])
    if name == "mkl":
        return _try(runtime, _mkl_library(), [("dfti", _DFTI)])
    if name == "accelerate":
        path = _ACCELERATE_PATH if sys.platform == "darwin" else None
        return _try(runtime, path, [("accelerate", _ACCELERATE)])
    if name == "pyfftw":
        return _pair(runtime, _pyfftw_libraries())
    return _try(runtime, name, [("dfti", _DFTI), ("fftw", _FFTW)])


def use(runtime: ctypes.CDLL, name: str | None = None) -> str:
    """Put CPU FFTs on a library, by name or path, or on the best one found."""
    global _chosen
    name = name or os.environ.get("MRLANG_FFT_LIBRARY")
    if name:
        if not _install(runtime, name):
            raise RuntimeError(
                f"CPU FFT library {name!r}: not found, or without the DFTI or "
                "FFTW3 functions mrlang calls (see MRLANG_FFT_LIBRARY)"
            )
        _chosen = name
        return _chosen
    # oneMKL takes about half of DUCC0's time on Intel, more than it on AMD.
    mkl = ("torch", "mkl") if runtime.mrlang_cpu_is_intel() else ()
    for name in (*mkl, "built-in"):
        if _install(runtime, name):
            _chosen = name
            break
    return _chosen


def chosen() -> str:
    return _chosen


def describe() -> str:
    """The library in use, as plans show it."""
    return {
        "torch": "oneMKL (PyTorch's)",
        "mkl": "oneMKL",
        "accelerate": "Accelerate",
        "pyfftw": "FFTW (pyfftw's)",
        "built-in": "DUCC0 (built in)",
    }.get(_chosen, _chosen)
