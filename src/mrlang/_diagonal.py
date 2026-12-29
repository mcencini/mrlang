"""Private direct reduction for a fixed diagonal encoding on the CPU."""

from __future__ import annotations

import torch

from ._autograd import live, tracked
from ._linop import Diagonal, Multiply, Sampling, _once, as_given


def shifted(encoding: Multiply, b: torch.Tensor, *, lam: float) -> torch.Tensor:
    """Solve (A* A + lam I) x = b for a diagonal encoding A, explicitly.

    Each entry of A* A is the squared modulus of the corresponding entry
    of A. A positive shift gives a unique solution even on unsampled entries.
    The inputs are fixed and there is no iterative fallback.
    """
    if (
        type(encoding) not in (Diagonal, Sampling, Multiply)
        or encoding.ishape != encoding.oshape
    ):
        raise TypeError("expected a diagonal encoding")
    if encoding.pairs or encoding._rounded or getattr(encoding, "_rewritten", False):
        raise ValueError("need fixed full-precision weights")
    bounds = torch.finfo(torch.float32)
    if type(lam) not in (int, float) or not bounds.tiny <= lam <= bounds.max:
        raise ValueError("expected a positive normal-range FP32 shift")
    if tuple(b.shape) != encoding.ishape or not b.numel():
        raise ValueError("right side must match the nonempty image shape")
    # Keep one value on each broadcast axis, including a lazy Spread.
    w = _once(as_given(encoding))
    if live(encoding) or tracked(w) or tracked(b):
        raise ValueError("only fixed inputs are supported")
    if any(
        t.device.type != "cpu"
        or t.layout != torch.strided
        or t.dtype not in (torch.float32, torch.complex64)
        for t in (w, b)
    ):
        raise ValueError("expected CPU float32 or complex64 inputs")
    denominator = w.real.square()
    if w.is_complex():
        denominator.addcmul_(w.imag, w.imag)
    denominator.add_(lam)
    if not bool(torch.isfinite(denominator).all()):
        raise FloatingPointError("nonfinite shifted diagonal")
    # Divide the components by the real denominator directly. Forming a
    # complex reciprocal first can underflow for a large denominator.
    rhs = torch.view_as_real(b.resolve_conj()) if b.is_complex() else b
    x = rhs / (denominator.unsqueeze(-1) if b.is_complex() else denominator)
    if not bool(torch.isfinite(x).all()) or bool(((x == 0) & (rhs != 0)).any()):
        raise FloatingPointError("nonfinite or underflowed solution")
    return torch.view_as_complex(x) if b.is_complex() else x
