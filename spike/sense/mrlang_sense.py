"""Cartesian SENSE compiled by mrlang, callable from PyTorch with gradients.

``A = M F C``: coil maps, centered unitary FFT, sampling mask.  The compiled
library holds the forward, adjoint and normal operators, each in two
three variants: one specialised at compile time for 8 coils of 256 x 256,
one for any even sizes (read at run time) and a general one.  The first two
have the FFT centering and scaling folded into the neighbouring passes; the
general one leaves them to the runtime FFT kernel.  There is a CPU library
and a CUDA one; on CUDA odd sizes do not run yet.

Tensors cross as raw data pointers (no copy, no libtorch linkage).
"""

from __future__ import annotations

import ctypes
import pathlib

import torch

_HERE = pathlib.Path(__file__).parent
# A local build wins; otherwise the committed prebuilt library is used.
_BUILD = (
    _HERE / "build"
    if (_HERE / "build" / "libmrlang_sense.so").is_file()
    else _HERE / "prebuilt" / "linux-x86_64"
)
_STATIC_SHAPE = (8, 256, 256)
_LIBS: dict[str, ctypes.CDLL] = {}
#: Force a kernel variant ("static", "even" or "general") instead of letting
#: the shapes choose; for benchmarks.
VARIANT: str | None = None


def _suffix(shape) -> str:
    """Which compiled variant serves these sizes: the one specialised at
    compile time, the one for any even sizes, or the general one."""
    variant = VARIANT
    if variant is None:
        if tuple(shape) == _STATIC_SHAPE:
            variant = "static"
        elif all(n % 2 == 0 for n in shape[1:]):
            variant = "even"
        else:
            variant = "general"
    return {"static": "_8x256x256", "even": "_even", "general": ""}[variant]


def library(kind: str = "cpu") -> ctypes.CDLL:
    """The compiled library for a device kind (``"cpu"`` or ``"cuda"``).

    Both export the same entry points with the same signatures; only the
    pointers passed differ (host or device memory).
    """
    if kind not in _LIBS:
        if kind not in ("cpu", "cuda"):
            raise ValueError(f"no SENSE library for device type {kind!r}")
        name = "libmrlang_sense.so" if kind == "cpu" else "libmrlang_sense_cuda.so"
        lib = ctypes.CDLL(str(_BUILD / name))
        getattr(lib, f"mrlang_{kind}_fft_call_count").restype = ctypes.c_uint64
        getattr(lib, f"mrlang_{kind}_fft_unfolded_count").restype = ctypes.c_uint64
        if kind == "cuda":
            lib.mrlang_cuda_last_error.restype = ctypes.c_char_p
            for fn in ("launch_count", "allocation_count", "cached_bytes"):
                getattr(lib, f"mrlang_cuda_{fn}").restype = ctypes.c_uint64
        _LIBS[kind] = lib
    return _LIBS[kind]


def fft_counts(kind: str = "cpu") -> tuple[int, int]:
    """FFT kernel calls so far, and how many had to center or scale themselves."""
    lib = library(kind)
    return (
        int(getattr(lib, f"mrlang_{kind}_fft_call_count")()),
        int(getattr(lib, f"mrlang_{kind}_fft_unfolded_count")()),
    )


def cuda_counts() -> dict[str, int]:
    """What the CUDA runtime did so far: kernel launches, device allocations
    for temporaries (cache misses) and bytes held in its cache."""
    lib = library("cuda")
    return {
        "launches": int(lib.mrlang_cuda_launch_count()),
        "allocations": int(lib.mrlang_cuda_allocation_count()),
        "cached_bytes": int(lib.mrlang_cuda_cached_bytes()),
    }


def _memref(t: torch.Tensor) -> list:
    """The C arguments of an MLIR memref: two pointers, offset, sizes, strides."""
    ptr = ctypes.c_void_p(t.data_ptr())
    return [ptr, ptr, ctypes.c_int64(0)] + [
        ctypes.c_int64(n) for n in (*t.shape, *t.stride())
    ]


def _call(
    name: str, src: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor, out_shape
) -> torch.Tensor:
    if maps.dim() != 3 or mask.shape != maps.shape[1:]:
        raise ValueError(
            "expected maps of shape (coils, nx, ny) and a mask of shape (nx, ny)"
        )
    if not (src.device == maps.device == mask.device):
        raise ValueError("all tensors must be on the same device")
    kind = src.device.type
    lib = library(kind)
    src = src.to(torch.complex64).contiguous()
    maps = maps.to(torch.complex64).contiguous()
    mask = mask.to(torch.float32).contiguous()
    out = torch.empty(out_shape, dtype=torch.complex64, device=src.device)
    suffix = _suffix(maps.shape)
    args = (*_memref(src), *_memref(maps), *_memref(mask), *_memref(out))
    if kind == "cpu":
        getattr(lib, name + suffix)(*args)
        return out
    # Make this tensor's card the current one for the driver calls.
    with torch.cuda.device(src.device):
        lib.mrlang_cuda_clear_error()
        getattr(lib, name + suffix)(*args)
        error = lib.mrlang_cuda_last_error().decode()
    if error:
        raise RuntimeError(f"mrlang CUDA kernel failed: {error}")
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
