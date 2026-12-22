"""Call the MLIR-generated kernel from PyTorch, with gradients.

The library is loaded with ctypes.  Tensors cross as raw data pointers (no
copy, no libtorch linkage); the backward pass is the adjoint kernel wrapped in
a ``torch.autograd.Function``.
"""

from __future__ import annotations

import ctypes
import pathlib

import torch

_LIB = ctypes.CDLL(str(pathlib.Path(__file__).parent / "build" / "libmrlang_spike.so"))

# An MLIR `memref<?xcomplex<f32>>` argument expands to five C arguments:
# allocated pointer, aligned pointer, offset, size, stride (in elements).
_MEMREF = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
for _name in ("mrlang_diag_chain_apply", "mrlang_diag_chain_adjoint"):
    _fn = getattr(_LIB, _name)
    _fn.argtypes = _MEMREF * 4
    _fn.restype = None


def _memref(t: torch.Tensor):
    ptr = t.data_ptr()
    return (ptr, ptr, 0, t.numel(), 1)


def _flat(t: torch.Tensor, like: torch.Tensor | None = None) -> torch.Tensor:
    """A contiguous complex64 CPU view of ``t`` (copies only when it must)."""
    if t.device.type != "cpu":
        raise ValueError("this spike kernel is CPU only")
    if like is not None and t.shape != like.shape:
        t = t.expand(like.shape)
    return t.to(torch.complex64).contiguous()


def _run(fn, src: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    src = _flat(src)
    a, b = _flat(a, src), _flat(b, src)
    out = torch.empty_like(src)
    fn(*_memref(src), *_memref(a), *_memref(b), *_memref(out))
    return out


class _DiagChain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b):
        ctx.save_for_backward(a, b)
        return _run(_LIB.mrlang_diag_chain_apply, x, a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        # PyTorch wants A^H g for y = A x (conjugate Wirtinger convention).
        return _DiagChainAdjoint.apply(grad, a, b), None, None


class _DiagChainAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, a, b):
        ctx.save_for_backward(a, b)
        return _run(_LIB.mrlang_diag_chain_adjoint, y, a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        return _DiagChain.apply(grad, a, b), None, None


def diag_chain(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a * (b * x)`` in one fused pass.  Differentiable with respect to ``x``."""
    return _DiagChain.apply(x, a, b)


def diag_chain_adjoint(y: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``conj(b) * (conj(a) * y)`` in one fused pass."""
    return _DiagChainAdjoint.apply(y, a, b)
