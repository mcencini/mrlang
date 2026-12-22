"""Cartesian SENSE compiled by mrlang, callable from PyTorch with gradients.

``A = M F C``: coil maps, centered unitary FFT, sampling mask.  The compiled
library holds the forward, adjoint and normal operators, each in two
variants: one for any sizes and one specialised for 8 coils of 256 x 256,
where the compiler knows the sizes and folds the FFT centering and scaling
into the neighbouring passes.

Tensors cross as raw data pointers (no copy, no libtorch linkage).
"""

from __future__ import annotations

import ctypes
import pathlib

import torch

_HERE = pathlib.Path(__file__).parent
# A local build wins; otherwise the committed prebuilt library is used.
_BUILD = _HERE / "build" if (_HERE / "build" / "libmrlang_sense.so").is_file() else _HERE / "prebuilt" / "linux-x86_64"
_STATIC_SHAPE = (8, 256, 256)
_LIB: ctypes.CDLL | None = None


def library() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(_BUILD / "libmrlang_sense.so"))
        _LIB.mrlang_fft_call_count.restype = ctypes.c_uint64
        _LIB.mrlang_fft_unfolded_count.restype = ctypes.c_uint64
    return _LIB


def fft_counts() -> tuple[int, int]:
    """FFT kernel calls so far, and how many had to center or scale themselves."""
    lib = library()
    return int(lib.mrlang_fft_call_count()), int(lib.mrlang_fft_unfolded_count())


def _memref(t: torch.Tensor) -> list:
    """The C arguments of an MLIR memref: two pointers, offset, sizes, strides."""
    ptr = ctypes.c_void_p(t.data_ptr())
    strides = [s for s in t.stride()]
    return [ptr, ptr, ctypes.c_int64(0)] + [ctypes.c_int64(n) for n in (*t.shape, *strides)]


def _call(name: str, src: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor, out_shape) -> torch.Tensor:
    if src.device.type != "cpu":
        raise ValueError("this spike has a CPU library only")
    if maps.dim() != 3 or mask.shape != maps.shape[1:]:
        raise ValueError("expected maps of shape (coils, nx, ny) and a mask of shape (nx, ny)")
    src = src.to(torch.complex64).contiguous()
    maps = maps.to(torch.complex64).contiguous()
    mask = mask.to(torch.float32).contiguous()
    out = torch.empty(out_shape, dtype=torch.complex64)
    suffix = "_8x256x256" if tuple(maps.shape) == _STATIC_SHAPE else ""
    getattr(library(), name + suffix)(*_memref(src), *_memref(maps), *_memref(mask), *_memref(out))
    return out


def _check(x: torch.Tensor, shape, what: str) -> None:
    if tuple(x.shape) != tuple(shape):
        raise ValueError(f"{what} has shape {tuple(x.shape)}, expected {tuple(shape)}")


class _Forward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, maps, mask):
        ctx.save_for_backward(maps, mask)
        return _call("mrlang_sense_forward", x, maps, mask, maps.shape)

    @staticmethod
    def backward(ctx, grad):
        maps, mask = ctx.saved_tensors
        return _Adjoint.apply(grad, maps, mask), None, None


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, maps, mask):
        ctx.save_for_backward(maps, mask)
        return _call("mrlang_sense_adjoint", y, maps, mask, maps.shape[1:])

    @staticmethod
    def backward(ctx, grad):
        maps, mask = ctx.saved_tensors
        return _Forward.apply(grad, maps, mask), None, None


class _Normal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, maps, mask):
        ctx.save_for_backward(maps, mask)
        return _call("mrlang_sense_normal", x, maps, mask, maps.shape[1:])

    @staticmethod
    def backward(ctx, grad):
        maps, mask = ctx.saved_tensors
        return _Normal.apply(grad, maps, mask), None, None  # A^H A is self-adjoint


def forward(x: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``y = M F C x``: image ``(nx, ny)`` to k-space ``(coils, nx, ny)``."""
    _check(x, maps.shape[1:], "the image")
    return _Forward.apply(x, maps, mask)


def adjoint(y: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``x = C^H F^H M^H y``: k-space ``(coils, nx, ny)`` to image ``(nx, ny)``."""
    _check(y, maps.shape, "the k-space data")
    return _Adjoint.apply(y, maps, mask)


def normal(x: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``A^H A x`` in one compiled call (three passes and two FFTs)."""
    _check(x, maps.shape[1:], "the image")
    return _Normal.apply(x, maps, mask)
