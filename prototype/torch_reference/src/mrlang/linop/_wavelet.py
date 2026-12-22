"""Orthogonal periodic wavelet transform."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._base import Linop, _as_shape

__all__ = ["Wavelet"]

_SQ3 = math.sqrt(3.0)
_FILTERS = {
    "haar": [1 / math.sqrt(2), 1 / math.sqrt(2)],
    "db2": [
        (1 + _SQ3) / (4 * math.sqrt(2)),
        (3 + _SQ3) / (4 * math.sqrt(2)),
        (3 - _SQ3) / (4 * math.sqrt(2)),
        (1 - _SQ3) / (4 * math.sqrt(2)),
    ],
    "db4": [
        0.23037781330885523,
        0.7148465705525415,
        0.6308807679295904,
        -0.02798376941698385,
        -0.18703481171888114,
        0.030841381835986965,
        0.032883011666982945,
        -0.010597401784997278,
    ],
}


def _max_levels(n: int, flen: int) -> int:
    levels = 0
    while n % 2 == 0 and n >= flen and n >= 2:
        n //= 2
        levels += 1
    return levels


class Wavelet(Linop):
    """Multi-level orthogonal wavelet transform with periodic boundaries.

    Parameters
    ----------
    shape : sequence of int
        Trailing tensor shape.
    axes : sequence of int, optional
        Negative axes to transform.  Defaults to all axes of ``shape``.
    wavelet : {"haar", "db2", "db4"}
    levels : int, optional
        Number of decomposition levels.  Defaults to the largest number the
        axis lengths allow (each level needs an even length).

    The coefficients are stored in place (Mallat layout: the coarse
    approximation sits in the low-index corner), so the output has the same
    shape as the input and the transform is unitary.  Written with ``roll``
    and strided slicing only, so it runs on every PyTorch device and on
    complex tensors.
    """

    opname = "wavelet"
    unitary = True

    def __init__(
        self,
        shape,
        axes: Sequence[int] | None = None,
        wavelet: str = "db4",
        levels: int | None = None,
    ):
        shape = _as_shape(shape)
        if axes is None:
            axes = tuple(range(-len(shape), 0))
        axes = tuple(int(a) for a in axes)
        for a in axes:
            if not -len(shape) <= a < 0:
                raise ValueError("axes must be negative and index into shape")
        if wavelet not in _FILTERS:
            raise ValueError(
                f"unknown wavelet {wavelet!r}; choose from {sorted(_FILTERS)}"
            )
        super().__init__(shape, shape)
        self.axes = axes
        self.wavelet = wavelet
        low = _FILTERS[wavelet]
        flen = len(low)
        self._low = low
        self._high = [(-1) ** n * low[flen - 1 - n] for n in range(flen)]
        possible = min(_max_levels(shape[a], flen) for a in axes)
        if levels is None:
            levels = possible
        if levels > possible:
            raise ValueError(
                f"{levels} levels requested but shape {shape} along axes {axes} "
                f"allows {possible} with wavelet {wavelet!r}"
            )
        self.levels = int(levels)

    def _attrs(self):
        return {"axes": self.axes, "wavelet": self.wavelet, "levels": self.levels}

    # One level along one axis ------------------------------------------
    def _analysis(self, x, axis):
        low = high = None
        for n, (h, g) in enumerate(zip(self._low, self._high, strict=False)):
            s = torch.roll(x, -n, axis)
            s = s[(Ellipsis, slice(None, None, 2)) + (slice(None),) * (-axis - 1)]
            low = s * h if low is None else low + s * h
            high = s * g if high is None else high + s * g
        return torch.cat([low, high], dim=axis)

    def _synthesis(self, c, axis):
        n2 = c.shape[axis] // 2
        low, high = torch.split(c, n2, dim=axis)
        shape = list(c.shape)
        sel = (Ellipsis, slice(None, None, 2)) + (slice(None),) * (-axis - 1)
        up_low = torch.zeros(shape, dtype=c.dtype, device=c.device)
        up_high = torch.zeros(shape, dtype=c.dtype, device=c.device)
        up_low[sel] = low
        up_high[sel] = high
        out = None
        for n, (h, g) in enumerate(zip(self._low, self._high, strict=False)):
            term = torch.roll(up_low, n, axis) * h + torch.roll(up_high, n, axis) * g
            out = term if out is None else out + term
        return out

    def _corner(self, level):
        idx = [slice(None)] * len(self.ishape)
        for a in self.axes:
            idx[a] = slice(0, self.ishape[a] >> level)
        return (Ellipsis,) + tuple(idx)

    def _apply(self, x):
        out = x.clone()
        for level in range(self.levels):
            sel = self._corner(level)
            block = out[sel]
            for a in self.axes:
                block = self._analysis(block, a)
            out[sel] = block
        return out

    def _adjoint(self, y):
        out = y.clone()
        for level in reversed(range(self.levels)):
            sel = self._corner(level)
            block = out[sel]
            for a in reversed(self.axes):
                block = self._synthesis(block, a)
            out[sel] = block
        return out

    def _normal(self, x):
        return x
