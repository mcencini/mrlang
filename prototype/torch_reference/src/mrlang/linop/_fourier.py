"""Uniform Fourier transforms."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ._base import Linop, _as_shape

__all__ = ["FFT"]


class FFT(Linop):
    """Orthonormal FFT over ``axes`` of a tensor with trailing shape ``shape``.

    Parameters
    ----------
    shape : sequence of int
        Trailing tensor shape.
    axes : sequence of int, optional
        Negative axes to transform.  Defaults to all axes of ``shape``.
    centered : bool
        When ``True`` (default) the zero frequency and the image origin sit
        at index ``n // 2``, the usual MRI convention.

    The transform is unitary, so ``F.H @ F`` is the identity and the compiler
    removes it.
    """

    opname = "fft"
    unitary = True

    def __init__(self, shape, axes: Sequence[int] | None = None, centered: bool = True):
        shape = _as_shape(shape)
        if axes is None:
            axes = tuple(range(-len(shape), 0))
        axes = tuple(int(a) for a in axes)
        for a in axes:
            if not -len(shape) <= a < 0:
                raise ValueError("axes must be negative and index into shape")
        super().__init__(shape, shape)
        self.axes = axes
        self.centered = bool(centered)

    def _attrs(self):
        return {"axes": self.axes, "centered": self.centered}

    def _run(self, x, fn):
        if not x.is_complex():
            x = torch.complex(x, torch.zeros_like(x))
        if self.centered:
            x = torch.fft.ifftshift(x, dim=self.axes)
        x = fn(x, dim=self.axes, norm="ortho")
        if self.centered:
            x = torch.fft.fftshift(x, dim=self.axes)
        return x

    def _apply(self, x):
        return self._run(x, torch.fft.fftn)

    def _adjoint(self, y):
        return self._run(y, torch.fft.ifftn)

    def _normal(self, x):
        return x
