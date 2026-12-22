"""Call the MLIR-generated kernel from PyTorch, with gradients.

The libraries are loaded with ctypes.  Tensors cross as raw data pointers (no
copy, no libtorch linkage), host pointers for the CPU library and device
pointers for the CUDA one; the backward pass is the adjoint kernel wrapped in
a ``torch.autograd.Function``.
"""

from __future__ import annotations

import ctypes
import pathlib

import torch

_HERE = pathlib.Path(__file__).parent
# A local build wins; otherwise the committed prebuilt libraries are used.
_BUILD = (
    _HERE / "build"
    if (_HERE / "build").is_dir()
    else _HERE / "prebuilt" / "linux-x86_64"
)

# An MLIR `memref<?xcomplex<f32>>` argument expands to five C arguments:
# allocated pointer, aligned pointer, offset, size, stride (in elements).
_MEMREF = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
]
_KERNELS = ("mrlang_diag_chain_apply", "mrlang_diag_chain_adjoint")
_LIBS: dict[str, ctypes.CDLL] = {}


def library(kind: str) -> ctypes.CDLL:
    """The compiled library for a device kind (``"cpu"`` or ``"cuda"``).

    Both export the same entry points with the same signatures; only the
    pointers passed differ (host or device memory).
    """
    if kind not in _LIBS:
        if kind not in ("cpu", "cuda"):
            raise ValueError(f"no spike kernel for device type {kind!r}")
        name = "libmrlang_spike.so" if kind == "cpu" else "libmrlang_spike_cuda.so"
        lib = ctypes.CDLL(str(_BUILD / name))
        for fn_name in _KERNELS:
            fn = getattr(lib, fn_name)
            fn.argtypes = _MEMREF * 4
            fn.restype = None
        if kind == "cuda":
            lib.mrlang_cuda_last_error.restype = ctypes.c_char_p
            lib.mrlang_cuda_launch_count.restype = ctypes.c_uint64
        _LIBS[kind] = lib
    return _LIBS[kind]


def cuda_launch_count() -> int:
    """Kernels launched on a card so far (0 if the CUDA library never ran)."""
    return int(library("cuda").mrlang_cuda_launch_count()) if "cuda" in _LIBS else 0


def _memref(t: torch.Tensor):
    ptr = t.data_ptr()
    return (ptr, ptr, 0, t.numel(), 1)


def _flat(t: torch.Tensor, like: torch.Tensor | None = None) -> torch.Tensor:
    """A contiguous complex64 view of ``t`` (copies only when it must)."""
    if like is not None and t.shape != like.shape:
        t = t.expand(like.shape)
    return t.to(torch.complex64).contiguous()


def _run(
    name: str, src: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    src = _flat(src)
    a, b = _flat(a, src), _flat(b, src)
    if not (a.device == b.device == src.device):
        raise ValueError("all tensors must be on the same device")
    kind = src.device.type
    lib = library(kind)
    out = torch.empty_like(src)
    if kind == "cuda":
        # Make this tensor's card the current one for the driver calls.
        with torch.cuda.device(src.device):
            lib.mrlang_cuda_clear_error()
            getattr(lib, name)(*_memref(src), *_memref(a), *_memref(b), *_memref(out))
            error = lib.mrlang_cuda_last_error().decode()
        if error:
            raise RuntimeError(f"{name} on {src.device}: {error}")
    else:
        getattr(lib, name)(*_memref(src), *_memref(a), *_memref(b), *_memref(out))
    return out


class _DiagChain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b):
        ctx.save_for_backward(a, b)
        return _run("mrlang_diag_chain_apply", x, a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        # PyTorch wants A^H g for y = A x (conjugate Wirtinger convention).
        return _DiagChainAdjoint.apply(grad, a, b), None, None


class _DiagChainAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, a, b):
        ctx.save_for_backward(a, b)
        return _run("mrlang_diag_chain_adjoint", y, a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        return _DiagChain.apply(grad, a, b), None, None


def diag_chain(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a * (b * x)`` in one fused pass.  Differentiable with respect to ``x``."""
    return _DiagChain.apply(x, a, b)


def diag_chain_adjoint(
    y: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """``conj(b) * (conj(a) * y)`` in one fused pass."""
    return _DiagChainAdjoint.apply(y, a, b)
