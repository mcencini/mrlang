"""Loading the shipped runtime and kernel libraries."""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import functools
import hashlib
import importlib.metadata
import importlib.util
import os
import pathlib
import platform
import sys
import tempfile
import time
from collections.abc import MutableMapping

from . import _fft, _packed
from ._compile import (
    CPU_LEVELS,
    WAVELET_NAMES,
    NotOneKernel,
    build_library,
    host_target,
    leveled,
    symbol,
)

_KERNEL_DIR = pathlib.Path(
    os.environ.get("MRLANG_KERNELS", pathlib.Path(__file__).parent / "_kernels")
)
_RUNTIMES: dict[str, ctypes.CDLL] = {}
_CATALOGS: dict[tuple[str, bool], list[ctypes.CDLL]] = {}
_JIT: dict[str, ctypes.CDLL] = {}
_JIT_COMPILES = 0
#: Forms that the compiler was asked for and has no kernel for.
_SEVERAL_STEPS: set[str] = set()
_LEVEL: str | None = None
_SUFFIX = host_target().suffix
# Load now, symbols visible to libraries loaded later (Windows has no flags).
_GLOBAL = ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NOW", 0)


def jit_enabled() -> bool:
    return os.environ.get("MRLANG_JIT", "") not in ("", "0")


def jit_compile_count() -> int:
    """Forms compiled on this machine by this process (only with MRLANG_JIT=1)."""
    return _JIT_COMPILES


def cpu_level() -> str:
    """The instruction level CPU code runs at: the newest one built that this
    processor supports (``MRLANG_CPU_LEVEL`` overrides, for testing)."""
    global _LEVEL
    if _LEVEL is None:
        import torch

        forced = os.environ.get("MRLANG_CPU_LEVEL")
        if forced:
            if forced not in CPU_LEVELS:
                raise ValueError(
                    f"MRLANG_CPU_LEVEL={forced!r}: expected one of {', '.join(CPU_LEVELS)}"  # noqa: E501
                )
            _LEVEL = forced
        else:
            have = torch.backends.cpu.get_cpu_capability().upper()
            _LEVEL = {"AVX512": "x86-64-v4", "AVX2": "x86-64-v3"}.get(
                have, CPU_LEVELS[0]
            )
    return _LEVEL


def _file(stem: str, kind: str) -> pathlib.Path:
    name = f"{stem}_{kind}{_SUFFIX}"
    if kind == "cpu":
        return _packed.unpacked(leveled(_KERNEL_DIR / name, cpu_level()))
    return kernel_path(name)


@functools.cache
def _cuda_packages() -> tuple[pathlib.Path, ...]:
    """The libraries of the installed mrlang-cuda (src/cuda/) and of
    mrlang-cuda-lines (src/cuda_lines/), which it brings."""
    found = []
    for name in ("mrlang-cuda", "mrlang-cuda-lines"):
        spec = importlib.util.find_spec(name.replace("-", "_"))
        if spec is None or not spec.submodule_search_locations:
            continue
        try:
            ours = importlib.metadata.version("mrlang")
            theirs = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:  # a source checkout
            pass
        else:
            if ours != theirs:
                raise RuntimeError(
                    f"mrlang {ours} cannot load the libraries of {name} {theirs}; "
                    f"run `pip install mrlang[cuda]=={ours}`"
                )
        found.append(pathlib.Path(spec.submodule_search_locations[0]) / "_kernels")
    return tuple(found)


def kernel_path(name: str) -> pathlib.Path:
    """Where the library ``name`` is: beside the package or, for a card's, in
    one of the mrlang-cuda packages.  A path that is no file where there is none."""
    path = _packed.unpacked(_KERNEL_DIR / name)
    # A folder named by MRLANG_KERNELS is used alone.
    if path.is_file() or "MRLANG_KERNELS" in os.environ or "_cuda." not in name:
        return path
    theirs = (_packed.unpacked(folder / name) for folder in _cuda_packages())
    return next((p for p in theirs if p.is_file()), path)


def card_libraries() -> list[pathlib.Path]:
    """Every card library here."""
    folders = [_KERNEL_DIR]
    if "MRLANG_KERNELS" not in os.environ:
        folders += _cuda_packages()
    found = {p for folder in folders for p in folder.glob("*_cuda.so")}
    for packed in (p for folder in folders for p in folder.glob("*_cuda.so.xz")):
        library = packed.with_suffix("")
        found.discard(library)  # an old one, where a new one cannot be written
        found |= {p for p in [_packed.unpacked(library)] if p.is_file()}
    return sorted(found)


@functools.cache
def identity(kind: str) -> str:
    """What the libraries for a kind of device are, in a few letters: another build has
    others, and what was timed with it is not looked at again (``_choices``).  By all
    their bytes, once a process: a third of a second for the libraries of a card."""
    if kind == "cuda":
        found = card_libraries()
        if "MRLANG_LINES_LIBRARY" in os.environ:
            found.append(pathlib.Path(os.environ["MRLANG_LINES_LIBRARY"]))
    else:
        end = leveled(pathlib.Path(f"_cpu{_SUFFIX}"), cpu_level()).name
        here = {p.name.removesuffix(".xz") for p in _KERNEL_DIR.glob("*_cpu*")}
        found = [_packed.unpacked(_KERNEL_DIR / n) for n in here if n.endswith(end)]
    made = hashlib.sha256()
    for path in sorted(found):
        made.update(f"{path.name} {_packed.content(path)} ".encode())
    return made.hexdigest()[:16]


def card_hint(kind: str) -> str:
    """What to add to an error about a missing library of ``kind``: how to
    get the card's, where they are not installed."""
    if kind != "cuda" or kernel_path(f"runtime_cuda{_SUFFIX}").is_file():
        return ""
    if sys.platform.startswith("linux") and platform.machine() == "x86_64":
        return "; the CUDA libraries are not installed: run `pip install mrlang[cuda]`"
    return "; mrlang's CUDA libraries are built for Linux x86-64 only"


@ctypes.CFUNCTYPE(None)
def _GIVE_BACK() -> None:  # noqa: N802
    """What the runtime calls when the driver has no memory left: blocks that
    PyTorch keeps idle, which the planner counts as free, go back to it, and
    so do the line kernels' volumes (none of which run at that moment)."""
    import torch

    torch.cuda.empty_cache()
    _release_volumes()


def runtime(kind: str) -> ctypes.CDLL:
    if kind not in _RUNTIMES:
        if kind not in ("cpu", "cuda"):
            raise ValueError(f"mrlang has no backend for device type {kind!r} yet")
        path = _file("runtime", kind)
        if not path.is_file():
            raise RuntimeError(
                f"the mrlang runtime library {path} is missing"
                f"{card_hint(kind)} (in a source checkout, run tools/build_kernels.py)"
            )
        # Global, so that kernel libraries loaded afterwards bind to it.
        lib = ctypes.CDLL(str(path), mode=_GLOBAL)
        getattr(lib, f"mrlang_{kind}_fft_call_count").restype = ctypes.c_uint64
        getattr(lib, f"mrlang_{kind}_fft_unfolded_count").restype = ctypes.c_uint64
        if kind == "cpu":
            _attach_thread_pool(lib)
            lib.mrlang_cpu_fft_builtin_count.restype = ctypes.c_uint64
            _fft.use(lib)
            lib.mrlang_give_back.restype = ctypes.c_uint64
            lib.mrlang_keep_at_most.restype = ctypes.c_uint64
            lib.mrlang_keep_at_most.argtypes = [ctypes.c_uint64]
        if kind == "cuda":
            lib.mrlang_cuda_last_error.restype = ctypes.c_char_p
            lib.mrlang_cuda_fft_held_bytes.restype = ctypes.c_uint64
            for fn in ("launch_count", "allocation_count", "cached_bytes"):
                getattr(lib, f"mrlang_cuda_{fn}").restype = ctypes.c_uint64
            lib.mrlang_cuda_on_shortage(_GIVE_BACK)
        _RUNTIMES[kind] = lib
    return _RUNTIMES[kind]


def _preload_openmp() -> None:
    """PyTorch's OpenMP runtime, for the modules linked without one."""
    system = ["libgomp.so.1"] if sys.platform.startswith("linux") else []
    _preload([*map(str, _openmp_libraries()), *system], "PyTorch's OpenMP runtime")


_NUFFT: dict[str, ctypes.CDLL] = {}


def _openmp_libraries() -> list[pathlib.Path]:
    """PyTorch's own OpenMP runtime: GNU's on Linux, LLVM's on macOS, Intel's
    on Windows."""
    import torch

    root = pathlib.Path(torch.__file__).parent
    if sys.platform == "darwin":
        return sorted(root.glob("lib/libomp.dylib"))
    if sys.platform == "win32":
        return sorted(root.glob("lib/libiomp5md.dll"))
    names = sorted(root.glob("lib/libgomp*.so*"))
    return names + sorted(root.parent.glob("torch.libs/libgomp*.so*"))


def _preload(candidates: list[str], what: str) -> None:
    """Make a library the process has (or can find) visible to modules that
    were linked without it and bind to its symbols when they load."""
    for name in candidates:
        try:
            ctypes.CDLL(name, mode=_GLOBAL)
            return
        except OSError:
            continue
    raise RuntimeError(
        f"mrlang needs {what}, which neither PyTorch nor the system provides"
    )


def nufft_library(kind: str = "cpu") -> ctypes.CDLL:
    """The NUFFT module of a device kind: FINUFFT at this processor's
    instruction level, or cuFINUFFT.

    FINUFFT is linked without an OpenMP runtime and binds to PyTorch's, so
    its threads are PyTorch's pool.  cuFINUFFT carries the CUDA runtime
    statically and binds to the cuFFT PyTorch ships; no CUDA toolkit is
    needed on this machine.
    """
    if kind not in _NUFFT:
        if kind not in ("cpu", "cuda"):
            raise ValueError(f"mrlang has no NUFFT for device type {kind!r} yet")
        path = _file("nufft", kind)
        if not path.is_file():
            raise RuntimeError(
                f"the mrlang NUFFT module {path} is missing"
                f"{card_hint(kind)} (in a source checkout, run tools/build_nufft.py)"
            )
        if kind == "cpu":
            _preload_openmp()
        else:
            import torch

            torch.cuda.init()
            _preload(["libcufft.so.12", "libcufft.so.11", "libcufft.so.10"], "cuFFT")
        lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
        if kind == "cpu":
            shared = runtime("cpu")  # its FFT library, on the same threads
            lib.mrlang_cpu_nufft_set_fft(
                ctypes.cast(shared.mrlang_cpu_fft_strided_f32, ctypes.c_void_p),
                ctypes.cast(shared.mrlang_cpu_fft_strided_f64, ctypes.c_void_p),
            )
            sense = lib.mrlang_cpu_nufft_sense
            sense.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.mrlang_cpu_nufft_samples.argtypes = [ctypes.c_void_p] * 3
            lib.mrlang_cpu_nufft_set_memory(
                ctypes.cast(shared.mrlang_take, ctypes.c_void_p),
                ctypes.cast(shared.mrlang_give, ctypes.c_void_p),
            )
        _NUFFT[kind] = _nufft_entries(lib, kind)
    return _NUFFT[kind]


def _nufft_entries(lib, kind):
    """Bind the host ABI separately from driver initialization and setup."""
    pre = f"mrlang_{kind}_nufft_"
    getattr(lib, pre + "last_error").restype = ctypes.c_char_p
    create = getattr(lib, pre + "create")
    create.restype = ctypes.c_void_p
    create.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
    ]
    if kind == "cuda":  # the trajectory as it is, and a bound for a batch
        create.argtypes = create.argtypes[:5] + create.argtypes[6:] + [ctypes.c_int]
        lib.mrlang_cuda_nufft_plan.argtypes = [ctypes.c_void_p] * 3
        lib.mrlang_cuda_nufft_planned.argtypes = [ctypes.c_void_p]
        room = lib.mrlang_cuda_nufft_room
        room.restype = ctypes.c_int64
        room.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.mrlang_cuda_nufft_bits.restype = ctypes.c_int64
        lib.mrlang_cuda_nufft_bits.argtypes = [ctypes.c_void_p]
        lib.mrlang_cuda_nufft_tune.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.mrlang_cuda_nufft_tune.restype = None
        lib.mrlang_cuda_nufft_stages.argtypes = [ctypes.c_void_p]
        lib.mrlang_cuda_nufft_stages.restype = None
        lib.mrlang_cuda_nufft_samples.argtypes = [
            *[ctypes.c_void_p] * 3,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mrlang_cuda_nufft_grid.argtypes = [ctypes.c_void_p] * 2
        lib.mrlang_cuda_nufft_kernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mrlang_cuda_nufft_release.argtypes = [ctypes.c_void_p]
        lib.mrlang_cuda_nufft_release.restype = None
    getattr(lib, pre + "destroy").argtypes = [ctypes.c_void_p]
    getattr(lib, pre + "destroy").restype = None
    take = getattr(lib, pre + "take")
    take.argtypes = [ctypes.c_void_p] * (4 if kind == "cuda" else 2)
    take.restype = ctypes.c_int
    if hasattr(lib, pre + "matches"):
        getattr(lib, pre + "matches").argtypes = [ctypes.c_void_p] * 2
    getattr(lib, pre + "apply").argtypes = (
        [ctypes.c_void_p, ctypes.c_void_p]
        if kind == "cuda"
        else [ctypes.c_void_p, *[ctypes.c_int] * 2, *[ctypes.c_void_p] * 2]
    )
    return lib


_ON_BLOCKS: dict[tuple[str, str], ctypes.CDLL | None] = {}


def _on_blocks(name: str, kind: str) -> ctypes.CDLL | None:
    """A module that does something to every block of an image in place, as cut by
    the table of runtime/blocks.h, or None where it is not built."""
    if (name, kind) not in _ON_BLOCKS:
        lib = None
        path = _file(name, kind) if kind in ("cpu", "cuda") else None
        if path is not None and path.is_file():
            if kind == "cpu":
                _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            last = ctypes.c_int if kind == "cpu" else ctypes.c_void_p
            head = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float]
            fn = getattr(lib, f"mrlang_{kind}_{name}")
            fn.restype = ctypes.c_char_p  # null, or what went wrong
            fn.argtypes = [*head, ctypes.c_void_p, last]
            fn = getattr(lib, f"mrlang_{kind}_{name}_room")
            fn.restype = ctypes.c_int64
            fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            fn = getattr(lib, f"mrlang_{kind}_{name}_derivative")
            fn.restype = ctypes.c_char_p
            fn.argtypes = [*head, *(ctypes.c_void_p,) * 3, last]
        _ON_BLOCKS[name, kind] = lib
    return _ON_BLOCKS[name, kind]


def low_rank_library(kind: str) -> ctypes.CDLL | None:
    """The module that shrinks the singular values of image blocks in place
    (runtime/low_rank.h), or None where it is not built."""
    return _on_blocks("low_rank", kind)


def block_transform_library(kind: str) -> ctypes.CDLL | None:
    """The module that shrinks a transform of image blocks in place
    (runtime/block_transform.h), or None where it is not built."""
    return _on_blocks("block_transform", kind)


_WAVELET: dict[str, ctypes.CDLL | None] = {}


def wavelet_library(kind: str) -> ctypes.CDLL | None:
    """The module with wavelet transforms of any size (runtime/wavelet.h), or
    None where it is not built."""
    if kind not in _WAVELET:
        lib = None
        path = _file("wavelet", kind) if kind in ("cpu", "cuda") else None
        if path is not None and path.is_file():
            if kind == "cpu":
                _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            fn = getattr(lib, f"mrlang_{kind}_wavelet")
            fn.restype = ctypes.c_char_p  # null, or what went wrong
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int if kind == "cpu" else ctypes.c_void_p,
            ]
            # Its lines are compiled with the kernels.
            if kind == "cpu":
                kernels = next(iter(_libraries("cpu", False)), None)
                if not hasattr(kernels, WAVELET_NAMES[0]):
                    lib = None
                else:
                    held = [getattr(kernels, name) for name in WAVELET_NAMES]
                    lines = [ctypes.cast(f, ctypes.c_void_p) for f in held]
                    lib.mrlang_cpu_wavelet_lines((ctypes.c_void_p * len(lines))(*lines))
        _WAVELET[kind] = lib
    return _WAVELET[kind]


_DESIGN: list[ctypes.CDLL | None] = []


def design_library() -> ctypes.CDLL | None:
    """The gradient design module (runtime/design), or None where it is not
    built.  It runs on the host only."""
    if not _DESIGN:
        lib = None
        path = _file("design", "cpu")
        if path.is_file():
            _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            p, n, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
            signatures = {
                "pns": [ctypes.c_int, p, p, n, n, d, p],
                "pns_adjoint": [ctypes.c_int, p, p, p, n, n, d, p],
                "sweep": [p, n, p, p, ctypes.c_int, p, p, n, p, p, p],
                "bands": [p, n, d, p, n, p, p, p, p],
                "curve": [p, n, p, n, p, p, p, p],
                "lobe": [p, p, ctypes.c_int, p, p, p, p],
                "lobes": [p, p, ctypes.c_int, p, p, p, p],
                "diffusion": [p, ctypes.c_int, p, p, p, p],
                "root_flip": [p, n, p, n, d, n, p, p],
                "remez": [p, n, p, p, p, n, ctypes.c_int, ctypes.c_int],
            }
            for name, argtypes in signatures.items():
                fn = getattr(lib, f"mrlang_cpu_design_{name}")
                fn.restype = ctypes.c_char_p  # null, or what went wrong
                fn.argtypes = argtypes
            lib.mrlang_cpu_design_take.restype = None
            lib.mrlang_cpu_design_take.argtypes = [p, p]
        _DESIGN.append(lib)
    return _DESIGN[0]


_SOLVERS: dict[tuple[str, bool], ctypes.CDLL | None] = {}


def solver_library(kind: str, wide: bool = False) -> ctypes.CDLL | None:
    """The iterative solvers in C++ (runtime/solvers.h), for arrays in double
    precision if ``wide``, or None where the module is not built."""
    if (kind, wide) not in _SOLVERS:
        lib = None
        name = "solvers64" if wide else "solvers"
        path = _file(name, kind) if kind in ("cpu", "cuda") else None
        if path is not None and path.is_file():
            if kind == "cpu":
                _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            i64, f64, ptr = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
            where = [ctypes.c_int] if kind == "cpu" else [ptr, ptr]
            for name, result, args in (
                ("lanczos", f64, [ptr, i64, i64, f64]),
                ("each", i64, [ptr]),
                ("gauss_newton", i64, [ptr]),
                ("nmapg", i64, [ptr, ptr]),
                ("downhill", i64, [ptr, ptr]),
                ("layer", i64, [ptr]),
                ("descent", i64, [ptr]),
                ("lbfgs", i64, [ptr]),
                (
                    "least_squares",
                    i64,
                    [ptr, ptr, i64, i64, i64, i64, f64, f64, ctypes.c_int, ptr],
                ),
                (
                    "least_squares_measure",
                    i64,
                    [ptr, ptr, i64, i64, f64, ctypes.c_int, ptr],
                ),
                ("least_squares_cg", i64, [ptr, i64, i64, i64, f64, f64]),
                ("small_room", i64, [ptr, ctypes.c_int]),
                ("small", i64, [ptr, ptr, ctypes.c_int, ptr]),
                ("halve", None, [ptr, ptr, i64]),
                ("unhalve", None, [ptr, ptr, i64]),
                ("mix", i64, [ptr, ptr, ptr, f64]),
                ("varpro", i64, [ptr]),
                ("varpro_along", i64, [ptr, ctypes.c_int]),
                ("adam", None, [ptr] * 5 + [i64, ctypes.c_int] + [f64] * 4 + [i64]),
            ):
                if wide and name.startswith(("varpro", "small")):
                    continue
                fn = getattr(lib, f"mrlang_{kind}_{name}")
                fn.restype, fn.argtypes = result, args + where
            if kind == "cpu":
                lib.mrlang_cpu_shrink.restype = None
                lib.mrlang_cpu_shrink.argtypes = [ptr, ptr, f64, *where]
            if kind == "cuda":
                lib.mrlang_cuda_solver_reads.restype = i64
                lib.mrlang_cuda_solver_scalars.restype = i64
                there = [ptr, ctypes.POINTER(i64)]
                lib.mrlang_cuda_turned.argtypes = [
                    *(*there, *there, ctypes.POINTER(i64)),
                    *(ctypes.c_int, ptr),
                ]
                table, num = ctypes.POINTER(i64), ctypes.c_int
                lib.mrlang_cuda_turned_within.argtypes = [
                    *(ptr, i64, table, table, table, num, num, ptr),
                    *(ctypes.POINTER(num), ptr),
                ]
        _SOLVERS[kind, wide] = lib
    return _SOLVERS[kind, wide]


_NETWORKS: dict[str, ctypes.CDLL | None] = {}


def network_library(kind: str) -> ctypes.CDLL | None:
    """The module with fused steps of denoising networks (runtime/group_norm.h
    and, on CUDA, neighbourhood attention), or None where it is not built."""
    if kind not in _NETWORKS:
        lib = None
        path = _file("networks", kind) if kind in ("cpu", "cuda") else None
        if path is not None and path.is_file():
            if kind == "cpu":
                _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            ptr, f32, num = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
            affine = [ptr] * 5
            norm = getattr(lib, f"mrlang_{kind}_group_norm")
            vjp = getattr(lib, f"mrlang_{kind}_group_norm_vjp")
            norm.argtypes = [ptr, ptr, ptr, *affine, f32, num, num, ptr]
            vjp.argtypes = [ptr, ptr, ptr, ptr, *affine, num, ptr, ptr]
            if kind == "cpu":
                norm.restype = vjp.restype = None
                norm.argtypes += [num, num, num]
                vjp.argtypes += [num, num, num]
            else:
                norm.restype = vjp.restype = ctypes.c_char_p  # null, or what failed
                norm.argtypes += [num, num, ptr, ptr]
                vjp.argtypes += [num, num, ptr, ptr]
                lib.mrlang_cuda_group_norm_workspace.restype = ctypes.c_int64
                lib.mrlang_cuda_group_norm_workspace.argtypes = [ptr]
                for name in ("gather_dot", "gather_sum", "scatter_sum"):
                    fn = getattr(lib, f"mrlang_cuda_attention_{name}")
                    fn.restype = ctypes.c_char_p
                    fn.argtypes = [ptr, ptr, ptr, ptr, num, num, ptr]
            fn = getattr(lib, f"mrlang_{kind}_filter3")  # and the stream, or threads
            fn.restype = num if kind == "cpu" else ctypes.c_char_p
            last = num if kind == "cpu" else ptr
            taps = [ptr] * (kind == "cuda")
            fn.argtypes = [ptr, ptr, ptr, ptr, *taps, ptr, ptr, f32, num, last]
            pull = getattr(lib, f"mrlang_{kind}_weights3")
            bend = getattr(lib, f"mrlang_{kind}_bend_and_sum")
            pull.restype = bend.restype = fn.restype
            pull.argtypes = [ptr, ptr, ptr, ptr, ptr, num, last]
            bend.argtypes = [ptr, ptr, ctypes.c_int64, ptr, f32, f32, ptr, num, last]
            turn = getattr(lib, f"mrlang_{kind}_turn_on")
            turn.argtypes = [ptr, ptr, ptr, ctypes.c_int64, ptr, last]
            turn.restype = fn.restype
        _NETWORKS[kind] = lib
    return _NETWORKS[kind]


_ADJOINT: dict[str, ctypes.CDLL | None] = {}


def adjoint_library(kind: str) -> ctypes.CDLL | None:
    """The simulation backwards (runtime/epg_adjoint.h), or None where the
    module is not built."""
    if kind not in _ADJOINT:
        lib = None
        path = _file("epg_adjoint", kind) if kind in ("cpu", "cuda") else None
        if path is not None and path.is_file():
            if kind == "cpu":
                _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            i64, i32, ptr = ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p
            fn = getattr(lib, f"mrlang_{kind}_epg_adjoint")
            fn.restype = i64
            fn.argtypes = [ptr, i64, i32, i64 if kind == "cpu" else ptr]
        _ADJOINT[kind] = lib
    return _ADJOINT[kind]


_SMALL: dict[tuple[str, str], ctypes.CDLL | None] = {}


def _module(name: str, kind: str, arguments: list, entry="") -> ctypes.CDLL | None:
    """A hand-written module with one entry, ``mrlang_{kind}_{entry or name}``, or None
    where it is not built.  On a card a stream follows its arguments."""
    if (name, kind) not in _SMALL:
        lib = None
        path = _file(name, kind) if kind in ("cpu", "cuda") else None
        if path is not None and path.is_file():
            if kind == "cpu":
                _preload_openmp()
            lib = ctypes.CDLL(str(path), mode=getattr(os, "RTLD_NOW", 0))
            fn = getattr(lib, f"mrlang_{kind}_{entry or name}")
            fn.restype = ctypes.c_int64
            fn.argtypes = arguments + [ctypes.c_void_p] * (kind == "cuda")
        _SMALL[name, kind] = lib
    return _SMALL[name, kind]


def pools_library(kind: str) -> ctypes.CDLL | None:
    """Operators of exchanging pools (runtime/pools.h)."""
    return _module("pools", kind, [ctypes.c_void_p])


def pulse_library(kind: str) -> ctypes.CDLL | None:
    """Sampled pulses (runtime/pulse.h)."""
    return _module("pulse", kind, [ctypes.c_void_p, ctypes.c_int32])


def igrog_library(kind: str) -> ctypes.CDLL | None:
    """Samples moved to the grid (runtime/igrog.h), for ``mrlang.tools``."""
    return _module("igrog", kind, [ctypes.c_void_p])


def inr_library(kind: str) -> ctypes.CDLL | None:
    """Images as small networks of the place (runtime/inr.h)."""
    lib = _module("inr", kind, [ctypes.c_void_p])
    if lib is not None and kind == "cpu":
        size = lib.mrlang_cpu_inr_size
        size.argtypes, size.restype = [ctypes.c_void_p], ctypes.c_int64
    return lib


def sampled_library(kind: str) -> ctypes.CDLL | None:
    """Samples on the grid, gathered and scattered (runtime/sampled.h)."""
    lib = _module("sampled", kind, [ctypes.c_void_p])
    if lib is not None:
        gram = getattr(lib, f"mrlang_{kind}_sampled_gram")
        gram.argtypes = [ctypes.c_void_p] * (1 + (kind == "cuda"))
        gram.restype = ctypes.c_int64
        if kind == "cpu":
            lib.mrlang_cpu_sampled_gram_plan.argtypes = [ctypes.c_int64] * 9
            lib.mrlang_cpu_sampled_gram_plan.restype = ctypes.c_int32
    return lib


def series_library(kind: str) -> ctypes.CDLL | None:
    """Images of few samples, with unknown coils or known ones, and what a system
    couples within a voxel (runtime/series.h)."""
    lib = _module("series", kind, [ctypes.c_void_p] * 5, "samples")
    for name in ("factor", "within") if lib else ():
        run = getattr(lib, f"mrlang_{kind}_{name}")
        run.argtypes = [ctypes.c_void_p] * (5 + (kind == "cuda"))
        run.restype = ctypes.c_int64
    return lib


def repeats_library(kind: str) -> ctypes.CDLL | None:
    """Balanced trains whose pulses repeat (runtime/repeats.h)."""
    lib = _module("repeats", kind, [ctypes.c_void_p])
    if kind == "cpu" and lib is not None and "profile_check" not in vars(lib):
        check = getattr(lib, "mrlang_cpu_repeats_inputs", None)
        if check is not None:
            check.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 5
            check.restype = ctypes.c_int32
        lib.profile_check = check
    return lib


def similar_library(kind: str) -> ctypes.CDLL | None:
    """Low rank among similar patches (runtime/similar.h)."""
    here = [] if kind == "cuda" else [ctypes.c_int32]
    lib = _module("similar", kind, [ctypes.c_void_p] * (2 + (kind == "cuda")) + here)
    if lib is not None:
        room = getattr(lib, f"mrlang_{kind}_similar_room")
        room.argtypes, room.restype = [ctypes.c_void_p, *here], ctypes.c_int64
        if kind == "cpu":
            why = lib.mrlang_cpu_similar_refused
            why.argtypes, why.restype = [ctypes.c_void_p], ctypes.c_char_p
    return lib


def moments_library(kind: str) -> ctypes.CDLL | None:
    """Draws of noise and covariances (runtime/moments.h)."""
    takes = [ctypes.c_void_p, ctypes.c_int32, *[ctypes.c_int32] * (kind == "cpu")]
    lib = _module("moments", kind, takes, "draws")
    if lib is not None:
        sums, draws = (getattr(lib, f"mrlang_{kind}_{n}") for n in ("moments", "draws"))
        sums.argtypes, sums.restype = draws.argtypes, draws.restype
        group = getattr(lib, f"mrlang_{kind}_probe_group", None)
        if group is not None:
            group.argtypes, group.restype = draws.argtypes, draws.restype
    return lib


def trains_library() -> ctypes.CDLL | None:
    """Refocusing trains (runtime/trains.h), on the host only."""
    return _module("trains", "cpu", [ctypes.c_void_p, ctypes.c_int32])


def formula_library(kind: str) -> ctypes.CDLL | None:
    """Signal equations that a user wrote (runtime/formula.h).  Programs are written by
    the host's library, for a card too."""
    if kind == "cuda" and formula_library("cpu") is None:
        return None
    lib = _module("formula", kind, [ctypes.c_void_p] * (2 if kind == "cpu" else 5))
    if lib is not None and kind == "cuda":
        most = lib.mrlang_cuda_formula_most
        most.argtypes, most.restype = [ctypes.c_int64], ctypes.c_int64
    if lib is not None and kind == "cpu":
        write, read = lib.mrlang_cpu_formula_write, lib.mrlang_cpu_formula_read
        sizes = [ctypes.c_int64] * 6
        write.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, *sizes]
        write.argtypes += [ctypes.c_void_p] * 2
        write.restype = ctypes.c_void_p
        read.argtypes, read.restype = [ctypes.c_void_p] * 4, None
        cones, size = lib.mrlang_cpu_formula_cones, lib.mrlang_cpu_formula_cones_size
        size.argtypes, size.restype = [ctypes.c_int64] * 5, ctypes.c_int64
        cones.argtypes = [ctypes.c_void_p, *[ctypes.c_int64] * 5, ctypes.c_void_p]
        cones.restype = ctypes.c_int64
        lib.mrlang_cpu_formula_drop.argtypes = [ctypes.c_void_p]
        lib.mrlang_cpu_formula_drop.restype = None
    return lib


def real_filter_library(kind: str) -> ctypes.CDLL | None:
    """Filters of real images in k-space (runtime/real_filter.h).  Last comes the
    runtime's transform, or a card's tables."""
    lib = _module("real_filter", kind, [ctypes.c_void_p] * 4)
    if lib is not None:
        why = getattr(lib, f"mrlang_{kind}_real_filter_error")
        why.argtypes, why.restype = [], ctypes.c_char_p
        if kind == "cuda":
            lib.mrlang_cuda_real_filter_takes.argtypes = [ctypes.c_void_p]
    return lib


def rules_library() -> ctypes.CDLL | None:
    """The rules that decide (runtime/common/rules.h), on the host."""
    return _module("rules", "cpu", [ctypes.c_void_p, ctypes.c_void_p])


def rewrite_library() -> ctypes.CDLL:
    """The compiler's rules for products (compiler/lib/Rewriter): one library
    for all instruction levels."""
    if ("rewrite", "cpu") not in _SMALL:
        path = kernel_path(f"rewrite_cpu{_SUFFIX}")
        if not path.is_file():
            raise RuntimeError(
                f"{path} is missing, which holds the rules operators are put "
                "together by: tools/build_rewriter.py builds it"
            )
        lib = ctypes.CDLL(str(path))
        lib.mrlang_cpu_rewrite.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.mrlang_cpu_rewrite.restype = ctypes.c_int64
        _SMALL["rewrite", "cpu"] = lib
    return _SMALL["rewrite", "cpu"]


def _attach_thread_pool(lib: ctypes.CDLL) -> None:
    """Hand the runtime PyTorch's OpenMP thread pool, so one pool serves both
    and torch.set_num_threads governs it: through GNU's entry point on Linux,
    through the LLVM/Intel one on macOS and Windows.  Where neither is found,
    compiled code stays on one thread."""
    if sys.platform.startswith("linux"):
        setter, fork = "mrlang_set_thread_backend", "GOMP_parallel"
    else:
        setter, fork = "mrlang_set_openmp_fork", "__kmpc_fork_call"
    for path in _openmp_libraries():
        try:
            omp = ctypes.CDLL(str(path))
            entries = [
                ctypes.cast(getattr(omp, n), ctypes.c_void_p)
                for n in (fork, "omp_get_thread_num", "omp_get_num_threads")
            ]
        except (OSError, AttributeError):
            continue
        getattr(lib, setter)(*entries)
        lib.mrlang_set_max_threads(
            ctypes.cast(omp.omp_get_max_threads, ctypes.c_void_p)
        )
        return


def fft_library(name: str | None = None) -> str:
    """The library CPU FFTs run on, inside compiled operators and the NUFFT.

    The best one is chosen when mrlang loads: ``"torch"`` (the oneMKL inside
    PyTorch), ``"mkl"``, ``"accelerate"`` or ``"built-in"`` (DUCC0).  Given a
    name, or the path of a library with FFTW3's or DFTI's interface, switches
    to it; ``MRLANG_FFT_LIBRARY`` does the same from outside.
    """
    lib = runtime("cpu")
    return _fft.use(lib, name) if name else _fft.chosen()


def threads_attached() -> bool:
    """True if compiled CPU code runs on PyTorch's thread pool."""
    return bool(runtime("cpu").mrlang_has_thread_backend())


def _jit(text: str, even: bool, kind: str):
    """Compile a form the catalog lacks, into a bounded per-user cache."""
    global _JIT_COMPILES
    name = symbol(text, even)
    cache = pathlib.Path(
        os.environ.get("MRLANG_CACHE", pathlib.Path.home() / ".cache" / "mrlang")
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}_{kind}{_SUFFIX}"
    target = leveled(path, cpu_level()) if kind == "cpu" else path
    key = str(target)
    if key in _JIT:
        return getattr(_JIT[key], name)

    # Load hits while eviction is excluded. Misses build in their own
    # directories so expensive compilations can run in parallel, even
    # within the same process (the linker uses PID-based output names).
    with _jit_publication(cache):
        if key not in _JIT and target.is_file():
            _JIT[key] = ctypes.CDLL(key)
        if key in _JIT:
            return getattr(_JIT[key], name)

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        output = pathlib.Path(tmp) / path.name
        if _SUFFIX == ".dll":
            import shutil

            implib = leveled(cache / f"runtime_{kind}.lib", cpu_level())
            shutil.copyfile(implib, output.parent / implib.name)
        build_library([(text, even)], kind, output, levels=(cpu_level(),))
        with _jit_publication(cache):
            _JIT_COMPILES += 1
            if key not in _JIT:
                if not target.is_file():
                    (output.parent / target.name).replace(target)
                _JIT[key] = ctypes.CDLL(key)
                limit = int(os.environ.get("MRLANG_CACHE_KERNELS", "256"))
                _trim_jit(cache, max(0, limit))
    return getattr(_JIT[key], name)


@contextlib.contextmanager
def _jit_publication(cache):
    # Already mapped libraries remain callable after unlink on POSIX.
    with (cache / ".jit.lock").open("a+b") as guard:
        if sys.platform == "win32":
            import msvcrt

            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(guard, fcntl.LOCK_EX)
        yield


def _trim_jit(cache, limit):
    files = []
    for path in cache.glob(f"mrlang_k_*{_SUFFIX}"):
        with contextlib.suppress(FileNotFoundError):
            files.append((path.stat().st_atime_ns, path))
    for _, old in sorted(files)[: max(0, len(files) - limit)]:
        try:
            old.unlink(missing_ok=True)
        except PermissionError:
            if sys.platform != "win32":
                raise
            # A loaded DLL stays locked until the last consumer exits.


def _libraries(kind: str, double: bool) -> list[ctypes.CDLL]:
    """The compiled kernels: of the linear operators, then of the signal models."""
    key = (kind, double)
    if key not in _CATALOGS:
        runtime(kind)  # what they call
        stems = ("kernels64",) if double else ("kernels", "models")
        paths = [_file(stem, kind) for stem in stems]
        _CATALOGS[key] = [ctypes.CDLL(str(p)) for p in paths if p.is_file()]
    return _CATALOGS[key]


def kernel(
    text: str,
    even: bool,
    kind: str,
    double: bool = False,
    better=None,
    inside=None,
    *,
    allow_jit: bool = True,
):
    """The compiled kernel of a form for a device kind, or None if the
    catalog does not have it (and JIT is off). With ``allow_jit=False``
    inspect installed kernels without compiling the candidate.
    Double-precision forms are in
    a catalog of their own (``kernels64``), which is not shipped.

    ``better(ways)`` names the one taken where there are several: the plain
    kernel, the generated line kernel, and the callbacks inside the library's
    transform (``_choices.py``).  ``inside()`` says how those treat the last axis
    (``_choices.inside``), or None where the operator does not run so."""
    runtime(kind)
    name = symbol(text, even)
    known = _libraries(kind, double)
    fn = next((f for c in known if (f := getattr(c, name, None))), None)
    if fn is None and allow_jit and jit_enabled() and name not in _SEVERAL_STEPS:
        try:
            fn = _jit(text, even, kind)
        except NotOneKernel:  # as without the compiler: runs of its factors, or passes
            _SEVERAL_STEPS.add(name)
    if fn is not None:
        fn.restype = None
    if not double and kind == "cuda" and "mri.dwt" in text and "mri.fft" not in text:
        # Whole levels at once (runtime/cuda/lines/wavelet.cuh), always the faster way.
        return _line_kernel(text, fn) or fn
    if double or not ("mri.fft" in text or "mri.fold" in text):
        return fn
    # A form with a centred transform has a line kernel in its even
    # spelling only; one without is the same for either parity.
    called = None
    if kind == "cuda" and (even or "centered" not in text):
        fused = _line_kernel(text, fn)
        called = _callback_kernel(text, fused or fn, inside)
    # On the CPU the same generated kernels run as panels of lines
    # (lines_cpu_*.so): the zero-filled convolution, flat images at their own
    # size, a plane to a core, and volumes at theirs, a coil at a time.
    elif kind == "cpu":
        fused = _panel_kernel(text, fn)
    else:
        fused = None
    ways = {"plain": fn, "lines": fused, "callbacks": called}
    ways = {name: way for name, way in ways.items() if way is not None}
    if len(ways) < 2:
        return fused or fn
    # A zero-filled convolution has its lengths chosen for the line kernel.
    if "{corner}" in text or better is None:
        return fused or fn
    asked = os.environ.get("MRLANG_LINES", "")
    asked = {"0": "plain", "1": "lines"}.get(asked, asked)
    if asked in ways:
        return ways[asked]
    return ways[better(ways)]


@functools.cache
def cpu_lines():
    """lines_cpu_<level>.so (tools/build_lines.py --host), or None."""
    path = _file("lines", "cpu")
    if not path.is_file() or os.environ.get("MRLANG_LINES_CPU") == "0":
        return None
    runtime("cpu")  # its transform and its threads
    return ctypes.CDLL(str(path))


def has_kernel(op, device) -> tuple[bool, bool]:
    """Whether the plain and the generated line kernel of ``op`` as a whole
    are installed, or the plain one is compiled on this machine."""
    from ._algebra import _unscaled
    from ._linop import form

    _, op = _unscaled(op)  # a step of its own
    text = form(op, device=device, defer_phases=True)[0]
    kernel(text, op._even(), device.type)  # opens the libraries
    name = symbol(text, op._even())
    plain = any(hasattr(lib, name) for lib in _CATALOGS[device.type, False])
    plain = plain or jit_enabled()
    return plain, line_kernel(op, device)


def compiled(op, device) -> bool:
    """Whether ``op`` as a whole, up to a number, was compiled to a generated line
    kernel."""
    from ._algebra import _unscaled
    from ._linop import form

    lib = lines() if device.type == "cuda" else cpu_lines()
    if lib is None:
        return False
    _, op = _unscaled(op)  # a step of its own
    return hasattr(lib, symbol(form(op, device=device, defer_phases=True)[0], True))


def line_kernel(op, device) -> bool:
    """Whether ``op`` as a whole, up to a number, runs in lines: as a generated kernel,
    or on a processor as passes, which are put together for any product with a
    transform."""
    from . import _composed
    from ._algebra import _unscaled
    from ._linop import FFT, _Adjoint

    if compiled(op, device):
        return True
    if device.type != "cpu" or cpu_lines() is None:
        return False
    _, op = _unscaled(op)
    if not any(
        isinstance(f.op if isinstance(f, _Adjoint) else f, FFT) for f in op._factors()
    ):
        return False
    return isinstance(_composed.composed(op, device), _composed.Composed)


def spokes(text: str):
    """The card's encoding of images of few samples with a model inside
    (``_between.spoke_form``), or None where it was not built."""
    entry = getattr(lines(), symbol(text, False), None)
    if entry is not None:
        entry.argtypes, entry.restype = [ctypes.c_void_p] * 6, ctypes.c_int64
    return entry


def folds(sets: int, places: int, length: int, transformed: bool) -> bool:
    """Whether the card's one-pass kernels for regular patterns
    (runtime/cuda/lines/fold.cu) take one with this many places falling on each
    other and short lines of this length."""
    ask = getattr(lines(), "mrlang_lines_folds", None)
    if ask is None:
        return False
    ask.argtypes, ask.restype = [ctypes.c_int64] * 4, ctypes.c_int
    return bool(ask(sets, places, length, int(transformed)))


def transforms(length: int) -> bool:
    """Whether the card's line kernels transform lines of this length themselves."""
    ask = getattr(lines(), "mrlang_lines_takes", None)
    if ask is None:
        return False
    ask.argtypes, ask.restype = [ctypes.c_int64], ctypes.c_int
    return bool(ask(length))


def strung_fits(length: int, rank: int, kernel: int) -> bool:
    """Whether a block of a card's kernel for volumes with a basis holds lines of this
    length of ``rank`` coefficients and what makes coil maps along them from ``kernel``
    places of k-space (runtime/cuda/lines/strips.cuh)."""
    ask = getattr(lines(), "mrlang_lines_strung", None)
    if ask is None:
        return False
    ask.argtypes, ask.restype = [ctypes.c_int64] * 3, ctypes.c_int
    return bool(ask(length, rank, kernel))


def series_fits(length: int, rank: int, volume: bool = False) -> bool:
    """Whether a block of a card's kernel for flat images, or for a ``volume``, holds
    lines of this length of ``rank`` coefficients (runtime/cuda/lines/fits.h)."""
    name = "mrlang_lines_columned" if volume else "mrlang_lines_series"
    ask = getattr(lines(), name, None)
    if ask is None:
        return False
    ask.argtypes, ask.restype = [ctypes.c_int64] * 2, ctypes.c_int
    return bool(ask(length, rank))


def _panel_kernel(text: str, plain):
    """The line kernel of a form with the host as its target, where one was
    built: the plain kernel's arguments, and 1 or 4 where it does not take
    the product (a pass not written for the host), when the plain one runs."""
    lib = cpu_lines()
    fused = None if lib is None else getattr(lib, symbol(text, True), None)
    if fused is None:
        return None
    fused.restype = ctypes.c_int

    def run(*args, instead: bool = True) -> bool:
        """``instead``: the plain kernel runs where this one does not take the
        product.  Whether there is a result."""
        code = fused(*args)
        if code in (1, 4) and plain is not None:
            if instead:
                LINE_CALLS["plain"] += 1
                plain(*args)
            return instead
        LINE_CALLS["fused"] += 1
        if code:
            raise RuntimeError(f"mrlang line kernel failed with code {code}")
        return True

    run.fused = True
    run.form = symbol(text, True)
    if plain is None or isinstance(plain, ctypes._CFuncPtr):
        # Both have an address: a solver's loop calls them without Python.
        run.line, run.plain = fused, plain
    return run


@functools.cache
def lines():
    """lines_cuda.so: forms written by the compiler as fused line-transform
    kernels (tools/build_lines.py), or None where it was not built."""
    path = kernel_path("lines_cuda.so")
    # Another build of the same kernels, for comparisons on a card
    # (tools/build_lines.py --dx: cuFFTDx as the transform).
    path = pathlib.Path(os.environ.get("MRLANG_LINES_LIBRARY", path))
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path))
    lib.mrlang_lines_stream.argtypes = [ctypes.c_void_p]
    lib.mrlang_lines_stream.restype = None
    return _lines_entries(lib)


def _lines_entries(lib):
    lib.mrlang_lines_stream.argtypes = [ctypes.c_void_p]
    lib.mrlang_lines_stream.restype = None
    lib.mrlang_lines_held_bytes.restype = ctypes.c_uint64
    lib.mrlang_lines_release.restype = None
    lib.mrlang_lines_tune.restype = ctypes.c_int
    lib.mrlang_lines_middle_waits.argtypes = [ctypes.c_void_p]
    lib.mrlang_lines_middle_waits.restype = None
    lib.mrlang_lines_middle_marks.restype = None
    lib.mrlang_lines_forget.restype = None
    lib.mrlang_lines_ends.argtypes = [ctypes.c_void_p]
    lib.mrlang_lines_ends.restype = None
    if hasattr(lib, "mrlang_lines_samples"):
        lib.mrlang_lines_samples.argtypes = [ctypes.c_void_p]
        lib.mrlang_lines_samples.restype = None
    lib.mrlang_lines_marked_wait.argtypes = [ctypes.c_void_p]
    lib.mrlang_lines_marked_wait.restype = ctypes.c_int
    # Blocks are found for the passes with our own transform (climb.h).
    lib.mrlang_lines_watch.argtypes = [ctypes.c_ulonglong]
    lib.mrlang_lines_watch.restype = None
    lib.mrlang_lines_blocks.argtypes = [ctypes.c_ulonglong, ctypes.c_int, ctypes.c_int]
    lib.mrlang_lines_blocks_forget.restype = None
    return lib


#: The lengths its kernels have (tools/build_lines.py ``--fast``).  Not 384: there our
#: own transform is faster (A40, 192^3, rank 4, 4 coils: 66.8 ms against 70.2, both in
#: 2936 MiB).
FAST_LENGTHS = {192, 256, 512}


def runs_on_card(archs: str, device=None) -> bool:
    """Whether machine code for the architectures ``archs`` ("86 89") runs on a
    card: that of its own generation (the 8 of 86) up to its own number.  Our
    other card libraries are PTX, which the driver compiles for the card it
    finds, Pascal (sm_60) or any later one; cuFFTDx's kernels are compiled here
    for the cards named, and launching one on another card is an error.  Without a card
    nothing is launched, and a schedule can still be planned: True."""
    import torch

    if not torch.cuda.is_available():
        return True
    major, minor = torch.cuda.get_device_capability(device)
    return any(int(a) // 10 == major and int(a) % 10 <= minor for a in archs.split())


def compiled_for(lib) -> str:
    """The architectures a line library says it was compiled for."""
    entry = lib.mrlang_lines_archs
    entry.restype = ctypes.c_char_p
    return entry().decode().replace("_", " ")


def fast_lines():
    """The line kernels compiled with cuFFTDx (``_fast_lines``), or None where
    they are not for the current card."""
    lib = _fast_lines()
    if lib is None or not runs_on_card(compiled_for(lib)):
        return None
    return lib


@functools.cache
def _fast_lines():
    """lines_fast_cuda.so: a few of the line kernels a second time, with
    cuFFTDx as the transform of a line (tools/build_lines.py --fast: the
    Toeplitz normal with a real subspace function at common lengths), or
    None where it was not built, with MRLANG_LINES_FAST=0, or beside another
    build named by MRLANG_LINES_LIBRARY.  A kernel of it answers 1 for what
    it was not compiled for, and the one of lines_cuda.so runs."""
    path = kernel_path("lines_fast_cuda.so")
    off = os.environ.get("MRLANG_LINES_FAST") == "0"
    if off or "MRLANG_LINES_LIBRARY" in os.environ or not path.is_file():
        return None
    if lines() is None:
        return None
    return _lines_entries(ctypes.CDLL(str(path)))


@functools.cache
def callback_lines():
    """callbacks_cuda.so: normal operators at the image's own size, with their
    load, middle and store linked into cuFFT's kernels when a plan is made
    (tools/build_lines.py --callbacks; runtime/cuda/lines/callbacks.cuh), or
    None where it was not built or cuFFT cannot (before CUDA 12.7, or without
    nvJitLink)."""
    import torch

    path = kernel_path("callbacks_cuda.so")
    if not path.is_file() or not torch.cuda.is_available():
        return None
    torch.cuda.init()
    home = pathlib.Path(torch.__file__).resolve().parent
    with contextlib.suppress(RuntimeError):
        _preload(["libcufft.so.12", "libcufft.so.11"], "cuFFT")
    # cuFFT links with nvJitLink, which PyTorch ships beside it but does not
    # load itself.
    for folder in (home / "lib", *home.parent.glob("nvidia/**/lib")):
        for file in sorted(folder.glob("libnvJitLink.so*")):
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(file), mode=_GLOBAL)
    lib = _lines_entries(ctypes.CDLL(str(path)))
    return lib if lib.mrlang_callbacks_ready() else None


def _callback_kernel(text: str, otherwise, inside):
    """The kernel of a form with its passes inside cuFFT's, or None.
    ``otherwise`` runs where a plan cannot be made."""
    lib = callback_lines()
    if inside is None or lib is None or not hasattr(lib, symbol(text, True)):
        return None
    alone = inside()
    if alone is None:
        return None
    run = _line_kernel(text, otherwise, [lib], (lib.mrlang_callbacks_last_alone, alone))
    if run is None:
        return None
    run.inside, run.in_place = True, None
    run.form = symbol(text, True), "callbacks"
    return run


def odd_kernel(op, device):
    """The kernel inside cuFFT for a normal operator with centred transforms of odd
    lengths, and its arguments, or None.  Between a transform and its adjoint centring
    is the function read half a period on, at any length (callbacks.cuh, `rolled`).
    The plain kernel has phases before and after either transform, read for every
    coil.  A40, 8 coils, ms and MiB: 135^3 7.7 and 40 to 5.1 and 20, 225^3 36.8 and 176
    to 24.6 and 88, 135^3 with 4 coefficients 33.9 and 304 to 23.4 and 152."""
    from . import _choices
    from ._linop import form

    # MRLANG_LINES_MOST (runtime/cuda/lines/fits.h) coefficients at once.
    if op._even() or _choices.mixed(op) > 16:
        return None
    text, weights = form(op, True, device=device)
    # Nothing stands in for it: the plain kernel's arguments are others.
    run = _callback_kernel(text, None, lambda: _choices.inside(op))
    return None if run is None else (run, weights)


def _passes_libraries() -> list:
    """The libraries of line kernels here, the one tried first in front."""
    return [lib for lib in (fast_lines(), lines()) if lib is not None]


def line_libraries() -> list:
    """All libraries of generated card kernels.  Each keeps its own stream,
    settings and scratch volumes."""
    inside = callback_lines()
    return _passes_libraries() + ([inside] if inside is not None else [])


def _adders(device) -> list:
    """The libraries whose kernels can add to what the output holds."""
    if device.type == "cuda":
        return line_libraries()
    lib = cpu_lines() if device.type == "cpu" else None
    return [lib] if hasattr(lib, "mrlang_lines_tune") else []


@contextlib.contextmanager
def adding(device, spend: bool = False):
    """Kernels in here that can add their answer to what the output holds.
    ``spend``: they may write over their input as well, which saves the passes of a
    turned volume one of their own."""
    libs = _adders(device)
    for lib in libs:
        lib.mrlang_lines_tune(6, 1)
        lib.mrlang_lines_tune(8, int(spend))
    try:
        yield
    finally:
        for lib in libs:
            lib.mrlang_lines_tune(6, 0)
            lib.mrlang_lines_tune(8, 0)


def can_add(device) -> bool:
    """Whether a kernel that ran since the last question can: it says so
    itself, as it asks whether it should (``keeps``, runtime/cuda/lines/lines.cuh)."""
    return any([lib.mrlang_lines_tune(7, 0) > 0 for lib in _adders(device)])


def heard_again(device) -> None:
    """``can_add`` answers yes to the next question."""
    for lib in _adders(device):
        lib.mrlang_lines_tune(7, 1)


@functools.cache
def host_settings():
    """``mrlang_lines_tune`` of the processor's line kernels, if those say what they
    can beside filling an array nobody reads; None for a library without that."""
    tune = getattr(cpu_lines(), "mrlang_lines_tune", None)
    return tune if tune is not None and tune(9, 0) >= 0 else None


def lines_between() -> tuple[int, ...]:
    """What the line kernels can do between their passes, as addresses for ``Between``
    (runtime/python/walk.h): wait for an event just before the first middle pass, record
    one behind the last, and have a stream wait for that."""
    names = "middle_waits", "middle_marks", "marked_wait"
    libs = line_libraries()
    return tuple(
        _address(getattr(lib, f"mrlang_lines_{n}")) for lib in libs for n in names
    )


def _release_volumes(device=None) -> int:
    import torch

    freed = 0
    for lib in line_libraries():
        held = int(lib.mrlang_lines_held_bytes())
        if held:
            with torch.cuda.device(device):
                torch.cuda.synchronize()
                lib.mrlang_lines_release()
            freed += held
    return freed


class _Heap(ctypes.Structure):
    """glibc's ``struct mallinfo2``; ``fordblks`` is what is free but kept."""

    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks "
            "keepcost"
        ).split()
    ]


@functools.cache
def _heap():
    """glibc's report on its heap and its way to give back; None elsewhere."""
    if sys.platform != "linux":
        return None
    libc = ctypes.CDLL(None)
    try:
        report, trim = libc.mallinfo2, libc.malloc_trim
    except AttributeError:  # musl, or a glibc before 2.33
        return None
    report.restype, report.argtypes = _Heap, []
    trim.restype, trim.argtypes = ctypes.c_int, [ctypes.c_size_t]
    return report, trim


@contextlib.contextmanager
def heap_returned():
    """Give the system what the C library keeps of the memory freed in here.

    A network's activations come from the C library's heap, which holds on to a
    freed piece while others above it are in use.  Large arrays never go there, so
    what follows a network cannot use it: 0.8 GB after the gradient of a DRUNet.
    Taking a page again costs time (about 4 GB a second), so this waits for a run
    that took fifty times as long."""
    start = time.perf_counter()
    try:
        yield
    finally:
        heap = _heap()
        if heap is not None:
            report, trim = heap
            if report().fordblks / 4e9 < (time.perf_counter() - start) / 50:
                trim(0)


def release_scratch(device=None) -> int:
    """Hand back the memory kept between calls.  On a card: the line kernels'
    two volumes of the largest size they ran at, the cuFFT plans' work areas
    and the generated kernels' temporaries; on the CPU the last alone, up to
    256 MiB (runtime/cpu/scratch.cpp).  All of it is taken again when next
    needed.  Answers the bytes freed.  The planner calls this before it calls
    memory short."""
    import torch

    if device is not None and torch.device(device).type == "cpu":
        lib = _RUNTIMES.get("cpu")
        return lib.mrlang_give_back() if lib is not None else 0
    freed = _release_volumes(device)
    lib = _RUNTIMES.get("cuda")
    if lib is not None:

        def kept():
            return lib.mrlang_cuda_fft_held_bytes() + lib.mrlang_cuda_cached_bytes()

        held = kept()
        if held:
            with torch.cuda.device(device):
                lib.mrlang_cuda_fft_release()
                lib.mrlang_cuda_release_cache()
            freed += held - kept()
    return freed


# Trial allocations are local to the current execution context. Other
# devices, nested trials and unsuccessful calls cannot reset this peak.
_ROOM = contextvars.ContextVar("kernel_room", default=None)


@contextlib.contextmanager
def measuring_room(device):
    token = _ROOM.set((device, 0))
    try:
        yield lambda: _ROOM.get()[1]
    finally:
        _ROOM.reset(token)


def room(size: int, device):
    """Allocate temporary storage and charge the active trial after success."""
    import torch

    from . import _stream

    left = _stream.manual(device)
    if left is not None and size > left:
        raise _stream.WorkspaceError(
            f"temporary storage requires {size} bytes, mr.memory budget "
            f"leaves {left} bytes after solver reservations"
        )
    out = torch.empty(size, dtype=torch.uint8, device=device)
    trial = _ROOM.get()
    if trial is not None and out.device == trial[0] and size > trial[1]:
        _ROOM.set((out.device, size))
    return out


def line_length(need: int) -> int:
    """A preferred padded length, or zero without a suitable line kernel."""
    from ._call import extension

    return extension().line_length(need) if lines() is not None else 0


def line_grid(spatial, whole=()) -> tuple[int, ...]:
    """The native planner's padded convolution grid, or an empty tuple."""
    from ._call import extension

    keep = tuple(whole) or (False,) * len(spatial)
    return extension().line_grid(tuple(spatial), keep, lines() is not None)


#: How often a line kernel ran, and how often it handed over to the plain
#: kernel instead (a length it does not take, a launch the card refused).
class _Counts(MutableMapping):
    """Numbers by name, in an array that C++ counts in too."""

    def __init__(self, *names: str) -> None:
        self.names, self.ran = names, (ctypes.c_int64 * len(names))()

    def __getitem__(self, name: str) -> int:
        return self.ran[self.names.index(name)]

    def __setitem__(self, name: str, n: int) -> None:
        self.ran[self.names.index(name)] = n

    def __delitem__(self, name: str) -> None:
        raise TypeError("the counts are fixed")

    def __iter__(self):
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)

    def __repr__(self) -> str:
        return repr(dict(self))


LINE_CALLS = _Counts("fused", "plain")


def tune_lines(**settings: int) -> dict[str, int]:
    """Set what a card may want different in the line kernels, without a
    rebuild, and return what was there: ``threads`` to a block (a multiple
    of 32), ``strided`` and ``inner``, the lines to a block along outer axes
    and along the innermost one (0 for the default, else 1 to 16), and
    ``bare``, the passes without their transforms (wrong answers; for timing
    the loads and stores alone; 2: without the table of the transforms
    too), and ``upto``, the pass after which a
    kernel stops (1 to 5, 0 for all; wrong answers, for timing each pass),
    and ``slabs``, how many slabs of the first axis the passes along the
    inner axes are taken in (0: the default of 4; 1: the whole volume; asked for,
    a volume is never taken in the three passes of cube.cuh), and
    ``keep``, with which a kernel adds its answer to what the output holds.
    ``threads`` 0 is the measured choice by length."""
    libs = line_libraries()
    if not libs:
        raise RuntimeError("no line kernels here (lines_cuda.so)")
    was = {}
    for i, name in enumerate(
        ("threads", "strided", "inner", "bare", "upto", "slabs", "keep")
    ):
        if name in settings:
            value = int(settings.pop(name))
            for lib in libs:
                was[name] = lib.mrlang_lines_tune(i, value)
            if was[name] < 0:
                raise ValueError(f"line kernels do not take this {name}")
    if settings:
        raise TypeError(f"unknown settings: {sorted(settings)}")
    return was


#: What the next line kernel does beside the product, or None.
_ENDS_ASKED = None
#: Its address, or 0: what the extension reads (runtime/python/call.cpp).
_ENDS_AT = ctypes.c_int64(0)


@contextlib.contextmanager
def lines_ends(ends):
    """The one line kernel that runs in here also does what ``ends`` (a
    ``_native.Ends``) says as it writes its answer, if it can, and says so in
    ``ends.done``.  A request that was not filled in (``parts`` null) is
    none: the same operator also runs outside conjugate gradients' step."""
    global _ENDS_ASKED
    if ends is None or not ends.parts:
        yield
        return
    ran, _ENDS_ASKED = LINE_CALLS["fused"], ends
    _ENDS_AT.value = ctypes.addressof(ends)
    try:
        yield
    finally:
        _ENDS_ASKED = None
        _ENDS_AT.value = 0
    if ends.done and LINE_CALLS["fused"] != ran + 1:
        raise RuntimeError("more than one kernel ran where a solver's sum was taken")


def passes_end(lib) -> bool:
    """Tells passes put together (``_composed.Composed``) what ``lines_ends`` asks for,
    if it does."""
    if _ENDS_ASKED is not None:
        lib.mrlang_lines_ends(ctypes.byref(_ENDS_ASKED))
    return _ENDS_ASKED is not None


class _Way(ctypes.Structure):
    """A form in one library.  Mirrors ``Way`` in runtime/common/lines.h."""

    _fields_ = [(n, ctypes.c_void_p) for n in ("fn", "stream", "ends", "tune", "news")]


_GIVE = ctypes.CFUNCTYPE(ctypes.c_int)
_HEARD = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
)


class _Lines(ctypes.Structure):
    """A form in all of them.  Mirrors ``Lines`` in runtime/common/lines.h."""

    _fields_ = [
        ("ways", ctypes.POINTER(_Way)),
        ("count", ctypes.c_int64),
        ("forget", ctypes.POINTER(ctypes.c_void_p)),
        ("libraries", ctypes.c_int64),
        ("plain", ctypes.c_void_p),
        ("other", ctypes.c_void_p),
        ("prepare", ctypes.c_void_p),
        ("prepared", ctypes.c_int64),
        ("give_back", _GIVE),
        ("heard", _HEARD),
        ("ran", ctypes.POINTER(ctypes.c_int64)),
    ]


@_GIVE
def _give_back() -> int:
    """What is held idle goes back to the card (``_GIVE_BACK``)."""
    import torch

    release_scratch()
    torch.cuda.empty_cache()
    return 0


def _address(fn) -> int | None:
    return None if fn is None else ctypes.cast(fn, ctypes.c_void_p).value


def _lines_of(found, heard=None, plain=None, prepare=None) -> _Lines:
    """What the loops in C++ start, given ``found``, functions and their libraries."""
    ways = (_Way * len(found))()
    for way, (lib, fused) in zip(ways, found, strict=True):
        way.fn = _address(fused)
        for entry in ("stream", "ends", "tune"):
            setattr(way, entry, _address(getattr(lib, f"mrlang_lines_{entry}")))
        way.news = None if heard is None else _address(lib.mrlang_lines_news)
    others = line_libraries()
    forget = (ctypes.c_void_p * len(others))(
        *(_address(lib.mrlang_lines_forget) for lib in others)
    )
    other = getattr(plain, "lines", None)
    return _Lines(
        ways,
        len(ways),
        forget,
        len(others),
        _address(plain) if other is None else None,
        None if other is None else ctypes.addressof(other),
        prepare and _address(prepare[0]),
        prepare[1] if prepare else 0,
        _give_back,
        heard or _HEARD(),
        LINE_CALLS.ran,
    )


def _line_kernel(text: str, plain, libraries=None, prepare=None):
    """The fused line-transform kernel of a form, where the compiler wrote
    one: it takes the arguments of the plain kernel and answers 1 when a
    length is not one it was compiled for, and ``plain`` runs: a compiled kernel or
    another of these.  ``prepare``: a function and a number that it is called with
    before each product.

    How it is started is C++ (runtime/common/lines.h), which the solvers' loops call
    themselves, given ``run.lines``."""
    name = symbol(text, True)
    if libraries is None:
        libraries = _passes_libraries()
    found = [(lib, getattr(lib, name, None)) for lib in libraries]
    found = [(lib, fused) for lib, fused in found if fused is not None]
    if not found:
        return None
    import torch

    start = solver_library("cpu")
    call = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    start.mrlang_lines_run.argtypes = [*call, *call]
    start.mrlang_lines_able.argtypes = call

    @_HEARD
    def heard(way: int, said: int, launch: int, what, us) -> None:
        from . import _choices

        device = torch.device("cuda", torch.cuda.current_device())
        _choices.hear(found[way][0], device, said, launch, what[:8], us[:2])

    lines = _lines_of(found, heard, plain, prepare)
    at = ctypes.byref(lines)

    def words(args):
        made = (ctypes.c_int64 * len(args))()
        for i, a in enumerate(args):
            made[i] = a if isinstance(a, int) else a.value or 0
        return made, len(args)

    def run(*args, instead: bool = True) -> bool:
        """Whether the product was taken, by this one or ``instead``."""
        stream = torch.cuda.current_stream().cuda_stream
        ends = None if _ENDS_ASKED is None else ctypes.byref(_ENDS_ASKED)
        code = start.mrlang_lines_run(at, *words(args), stream, ends, instead)
        if code > 0:
            raise RuntimeError(f"mrlang line kernel failed with code {code}")
        return code == 0

    def in_place(*args) -> bool:
        """Whether the kernel that would run may write over its input."""
        return bool(
            start.mrlang_lines_able(at, *words(args)) & 1
        )  # ``Able``, lines.cuh

    run.fused = True
    run.form = name
    run.lines = lines
    run.keeps = plain  # what `lines` points at
    # The others do not know the question, and would run.
    knows = all(lib.mrlang_lines_tune(9, 0) >= 0 for lib, _ in found)
    answers = "mri.ramp" in text or "mri.fold" in text  # turns.cuh, fold.cu
    run.in_place = in_place if answers and knows else None
    return run


def gridded_takes(shape, size) -> bool:
    """Whether the kernels of ``gridded_kernel`` take images of ``shape`` on fine grids
    of ``size``, both (z, y, x)."""
    lib = lines()
    if lib is None or not hasattr(lib, "mrlang_lines_grid_takes"):
        return False
    kind = ctypes.c_int64 * 3
    return bool(lib.mrlang_lines_grid_takes(kind(*shape), kind(*size)))


def gridded_kernel(op):
    """The kernel of a product with ``_gridded.Grid``, as a function of its samples
    (``_gridded.Samples``) and arguments that says whether it took them, or None where
    there is none: a card's only, and nothing else computes such a product."""
    from ._linop import form

    lib = lines()
    text = form(op, device="cuda", defer_phases=True)[0]
    if lib is None or not hasattr(lib, symbol(text, True)):
        return None
    run = _line_kernel(text, None, [lib])

    def told(samples, *args) -> bool:
        lib.mrlang_lines_samples(ctypes.addressof(samples))
        try:
            return run(*args, instead=False)
        finally:
            lib.mrlang_lines_samples(None)

    return told


def counters(kind: str = "cpu") -> dict[str, int]:
    """What the runtime has done so far; lets tests assert the plan that ran.

    ``fft_calls`` and ``fft_unfolded`` (FFT kernels that had to center or
    scale themselves) exist for every backend; CUDA adds ``launches``,
    ``allocations`` (device allocations for temporaries) and ``cached_bytes``.
    """
    lib = runtime(kind)
    out = {
        "fft_calls": int(getattr(lib, f"mrlang_{kind}_fft_call_count")()),
        "fft_unfolded": int(getattr(lib, f"mrlang_{kind}_fft_unfolded_count")()),
    }
    if kind == "cpu":
        # Plans the chosen FFT library refused, made with DUCC0 instead.
        out["fft_builtin"] = int(lib.mrlang_cpu_fft_builtin_count())
    if kind == "cuda":
        out.update(
            launches=int(lib.mrlang_cuda_launch_count()),
            allocations=int(lib.mrlang_cuda_allocation_count()),
            cached_bytes=int(lib.mrlang_cuda_cached_bytes()),
            line_bytes=sum(int(b.mrlang_lines_held_bytes()) for b in line_libraries()),
        )
    return out
