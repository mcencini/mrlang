"""Exponentials of many small matrices, in double precision.

PyTorch's ``matrix_exp`` is written for matrices of any size: on a card it took
490 ms for the four intervals of 65,536 voxels with an exchanging pool, where
the simulation itself took 50.  ``runtime/expm.h`` has matrices of up to 3 x 3
as kernels, and gets derivatives from the same code on dual numbers.
"""

from __future__ import annotations

import ctypes

import torch

from ._runtime import expm_library

LARGEST = 3  # as in runtime/expm.h


class _Problem(ctypes.Structure):
    """Mirrors ``Problem`` in runtime/expm.h."""

    _fields_ = [
        ("input", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("count", ctypes.c_int64),
        *((n, ctypes.c_int32) for n in ("n", "order", "complex", "moves")),
    ]


def _run(*parts: torch.Tensor) -> torch.Tensor:
    """One matrix each: exponentials, ``(1, ...)``.  With a direction ``D``
    also the derivative along it, ``(2, ...)``; with two, both derivatives and
    the second one, along D and then the other, ``(4, ...)``."""
    given = torch.stack([x.resolve_conj() for x in parts]).contiguous()
    order = len(parts) - 1
    out = torch.empty(
        (1 << order, *given.shape[1:]), dtype=given.dtype, device=given.device
    )
    n = given.shape[-1]
    count = given[0].numel() // n**2
    if not count:
        return out
    kind = given.device.type
    p = _Problem(given.data_ptr(), out.data_ptr(), count, n, order)
    p.complex, p.moves = given.is_complex(), order < 2
    fn = getattr(expm_library(kind), f"mrlang_{kind}_expm")
    if kind == "cpu":
        failed = fn(ctypes.byref(p))
    else:
        with torch.cuda.device(given.device):
            stream = torch.cuda.current_stream().cuda_stream
            failed = fn(ctypes.byref(p), stream)
    if failed:
        raise RuntimeError("the matrix exponential failed")
    return out


class _Slope(torch.autograd.Function):
    """The derivative of the exponential at ``X`` along ``D``."""

    @staticmethod
    def forward(X, D):
        return _run(X, D)[1]

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, G):
        # Linear in D with the derivative at X^H as its adjoint; and the
        # second derivative is symmetric, so the same holds for X.
        X, D = ctx.saved_tensors
        out = _run(X.mH, G, D.mH)
        return out[3], out[1]


class _Exp(torch.autograd.Function):
    @staticmethod
    def forward(X):
        return _run(X)[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def jvp(ctx, D):
        return _Slope.apply(*ctx.saved_tensors, D)

    @staticmethod
    def backward(ctx, G):
        return _Slope.apply(ctx.saved_tensors[0].mH, G)


def expm(X: torch.Tensor) -> torch.Tensor:
    """The exponential of each ``(..., n, n)`` matrix; differentiable forward
    and backward, and backward twice."""
    fits = X.shape[-1] <= LARGEST and X.dtype in (torch.float64, torch.complex128)
    if fits and expm_library(X.device.type) is not None:
        return _Exp.apply(X)
    return torch.linalg.matrix_exp(X)
