"""Loading the shipped runtime and kernel libraries."""

from __future__ import annotations

import ctypes
import os
import pathlib

from ._compile import CompileError, build_library, symbol

_KERNEL_DIR = pathlib.Path(os.environ.get("MRLANG_KERNELS", pathlib.Path(__file__).parent / "_kernels"))
_RUNTIMES: dict[str, ctypes.CDLL] = {}
_CATALOGS: dict[str, ctypes.CDLL | None] = {}
_JIT: dict[str, ctypes.CDLL] = {}
_JIT_COMPILES = 0


def jit_enabled() -> bool:
    return os.environ.get("MRLANG_JIT", "") not in ("", "0")


def jit_compile_count() -> int:
    """Forms compiled on this machine by this process (only with MRLANG_JIT=1)."""
    return _JIT_COMPILES


def runtime(kind: str) -> ctypes.CDLL:
    if kind not in _RUNTIMES:
        if kind not in ("cpu", "cuda"):
            raise ValueError(f"mrlang has no backend for device type {kind!r} yet")
        path = _KERNEL_DIR / f"runtime_{kind}.so"
        if not path.is_file():
            raise RuntimeError(f"the mrlang runtime library {path} is missing; run tools/build_kernels.py")
        # Global, so that kernel libraries loaded afterwards bind to it.
        lib = ctypes.CDLL(str(path), mode=os.RTLD_GLOBAL | os.RTLD_NOW)
        getattr(lib, f"mrlang_{kind}_fft_call_count").restype = ctypes.c_uint64
        getattr(lib, f"mrlang_{kind}_fft_unfolded_count").restype = ctypes.c_uint64
        if kind == "cpu":
            _attach_thread_pool(lib)
        if kind == "cuda":
            lib.mrlang_cuda_last_error.restype = ctypes.c_char_p
            for fn in ("launch_count", "allocation_count", "cached_bytes"):
                getattr(lib, f"mrlang_cuda_{fn}").restype = ctypes.c_uint64
        _RUNTIMES[kind] = lib
    return _RUNTIMES[kind]


def _attach_thread_pool(lib: ctypes.CDLL) -> None:
    """Hand the runtime PyTorch's OpenMP thread pool (GNU OpenMP builds), so
    one pool serves both and torch.set_num_threads governs it.  Where PyTorch
    uses another threading runtime, compiled code stays on one thread."""
    import torch

    names = sorted(pathlib.Path(torch.__file__).parent.glob("lib/libgomp*.so*"))
    names += sorted(pathlib.Path(torch.__file__).parent.parent.glob("torch.libs/libgomp*.so*"))
    for path in names:
        try:
            gomp = ctypes.CDLL(str(path))
            entries = [ctypes.cast(getattr(gomp, n), ctypes.c_void_p)
                       for n in ("GOMP_parallel", "omp_get_thread_num", "omp_get_num_threads")]
        except (OSError, AttributeError):
            continue
        lib.mrlang_set_thread_backend(*entries)
        return


def threads_attached() -> bool:
    """True if compiled CPU code runs on PyTorch's thread pool."""
    return bool(runtime("cpu").mrlang_has_thread_backend())


def _jit(text: str, even: bool, kind: str):
    """Compile a form the catalog lacks, into a bounded per-user cache."""
    global _JIT_COMPILES
    name = symbol(text, even)
    cache = pathlib.Path(os.environ.get("MRLANG_CACHE", pathlib.Path.home() / ".cache" / "mrlang"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}_{kind}.so"
    if not path.is_file():
        build_library([(text, even)], kind, path)
        _JIT_COMPILES += 1
        limit = int(os.environ.get("MRLANG_CACHE_KERNELS", "256"))
        files = sorted(cache.glob("mrlang_k_*.so"), key=lambda p: p.stat().st_atime)
        for old in files[: max(0, len(files) - limit)]:
            old.unlink(missing_ok=True)
    key = str(path)
    if key not in _JIT:
        _JIT[key] = ctypes.CDLL(key)
    return getattr(_JIT[key], name)


def kernel(text: str, even: bool, kind: str):
    """The compiled kernel of a form for a device kind, or None if the
    shipped catalog does not have it (and JIT is off)."""
    runtime(kind)
    if kind not in _CATALOGS:
        path = _KERNEL_DIR / f"kernels_{kind}.so"
        _CATALOGS[kind] = ctypes.CDLL(str(path)) if path.is_file() else None
    name = symbol(text, even)
    fn = getattr(_CATALOGS[kind], name, None) if _CATALOGS[kind] is not None else None
    if fn is None and jit_enabled():
        try:
            fn = _jit(text, even, kind)
        except CompileError:
            raise
    if fn is not None:
        fn.restype = None
    return fn


def counters(kind: str = "cpu") -> dict[str, int]:
    """What the runtime has done so far; lets tests assert the plan that ran.

    ``fft_calls`` and ``fft_unfolded`` (FFT kernels that had to center or
    scale themselves) exist for every backend; CUDA adds ``launches``,
    ``allocations`` (device allocations for temporaries) and ``cached_bytes``.
    """
    lib = runtime(kind)
    out = {"fft_calls": int(getattr(lib, f"mrlang_{kind}_fft_call_count")()),
           "fft_unfolded": int(getattr(lib, f"mrlang_{kind}_fft_unfolded_count")())}
    if kind == "cuda":
        out.update(launches=int(lib.mrlang_cuda_launch_count()),
                   allocations=int(lib.mrlang_cuda_allocation_count()),
                   cached_bytes=int(lib.mrlang_cuda_cached_bytes()))
    return out
