"""Private direct reduction for a fixed diagonal normal on the CPU."""

from __future__ import annotations

import torch

from ._autograd import live, tracked
from ._linop import Coils, Diagonal, Multiply, Sampling, _once, as_given
from ._norms import _squares


def shifted(
    encoding: Multiply, b: torch.Tensor, *, lam: float, gain: torch.Tensor | None = None
) -> torch.Tensor:
    """Solve (A* A + lam I) x = b for a pointwise encoding A.

    The diagonal of A* A is the squared modulus of each weight,
    summed over the output coil axis when present. Optional real gains
    multiply the coil maps before squaring. A positive shift
    gives a unique solution even on unsampled entries.
    The inputs are fixed and there is no iterative fallback.
    """
    if type(encoding) not in (Diagonal, Sampling, Multiply, Coils):
        raise TypeError("expected a diagonal or coil encoding")
    encoding._renew()
    coils = isinstance(encoding, Coils)
    shape = encoding.oshape[1:] if coils else encoding.oshape
    if shape != encoding.ishape:
        raise TypeError("only a coil map may add an output axis")
    if not all(encoding.oshape):
        raise ValueError("expected a nonempty stack of pointwise maps")
    if encoding.pairs or encoding._rounded or getattr(encoding, "_rewritten", False):
        raise ValueError("need fixed full-precision weights")
    bounds = torch.finfo(torch.float32)
    if type(lam) not in (int, float) or not bounds.tiny <= lam <= bounds.max:
        raise ValueError("expected a positive normal-range FP32 shift")
    if tuple(b.shape) != encoding.ishape or not b.numel():
        raise ValueError("right side must match the nonempty image shape")
    # Keep one value on each broadcast axis, including a lazy Spread.
    w = _once(as_given(encoding), first=1 if coils else 0)
    if live(encoding) or tracked(w) or tracked(b):
        raise ValueError("only fixed inputs are supported")
    if any(
        t.device != b.device
        or t.device.type not in ("cpu", "cuda")
        or t.layout != torch.strided
        or t.dtype not in (torch.float32, torch.complex64)
        for t in (w, b)
    ):
        raise ValueError("expected float32 or complex64 inputs on one device")
    components = torch.view_as_real(w) if w.is_complex() else w[..., None]
    if gain is None:
        denominator = _squares(components if coils else [components])
    else:
        if (
            not coils
            or gain.dtype != torch.float32
            or gain.device != b.device
            or tracked(gain)
            or gain.ndim != len(encoding.oshape)
            or gain.shape[0] != encoding.oshape[0]
            or torch.broadcast_shapes(gain.shape, encoding.oshape) != encoding.oshape
        ):
            raise ValueError("need fixed real gains matching coil output")
        # Scale one coil at a time. Shared maps and gains can vary along
        # different axes, so their full product could be much larger.
        denominator = _squares(
            coil * g[..., None] for coil, g in zip(components, gain, strict=True)
        )
    if denominator is None:
        raise ValueError("empty diagonal")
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
