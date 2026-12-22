"""MRI encoding operators, built by composing the general ones.

These constructors return ordinary operator graphs, so the compiler sees
their structure (and, for example, turns ``A.H @ A`` of a Cartesian SENSE
model into ``coils.H @ |mask|^2 @ coils`` wrapped around a single FFT pair).
"""

from __future__ import annotations

import torch

from ._base import Linop
from ._basic import Diagonal
from ._fourier import FFT
from ._nufft import NUFFT

__all__ = ["Coils", "CartesianSense", "NoncartesianSense", "TimeSegmented"]


def Coils(maps: torch.Tensor) -> Linop:
    """Multiply an image by coil sensitivity ``maps`` of shape ``(coils, *spatial)``."""
    maps = torch.as_tensor(maps)
    return Diagonal(maps, ishape=tuple(maps.shape[1:]))


def CartesianSense(maps: torch.Tensor, pattern: torch.Tensor | None = None) -> Linop:
    """Cartesian SENSE model ``pattern * FFT(maps * image)``.

    Parameters
    ----------
    maps : torch.Tensor
        Coil sensitivities, ``(coils, *spatial)``.
    pattern : torch.Tensor, optional
        Sampling pattern that broadcasts against ``(coils, *spatial)``;
        typically a real 0/1 mask of shape ``spatial``.

    Maps an image ``(*spatial)`` to k-space ``(coils, *spatial)``.
    """
    maps = torch.as_tensor(maps)
    spatial = tuple(maps.shape[1:])
    op = FFT(tuple(maps.shape), axes=tuple(range(-len(spatial), 0))) @ Coils(maps)
    if pattern is not None:
        pattern = torch.as_tensor(pattern)
        op = Diagonal(pattern, ishape=tuple(maps.shape)) @ op
    return op


def NoncartesianSense(
    maps: torch.Tensor,
    coords: torch.Tensor,
    weights: torch.Tensor | None = None,
    **nufft_options,
) -> Linop:
    """Non-Cartesian SENSE model ``sqrt(weights) * NUFFT(maps * image)``.

    Parameters
    ----------
    maps : torch.Tensor
        Coil sensitivities, ``(coils, *spatial)``.
    coords : torch.Tensor
        ``(*kshape, ndim)`` sample positions; see :class:`NUFFT`.
    weights : torch.Tensor, optional
        Density compensation of shape ``kshape``.  Its square root is applied,
        so the normal operator carries the full weights.
    **nufft_options
        Passed to :class:`NUFFT`.

    Maps an image ``(*spatial)`` to samples ``(coils, *kshape)``.
    """
    maps = torch.as_tensor(maps)
    spatial = tuple(maps.shape[1:])
    nufft = NUFFT(coords, spatial, **nufft_options)
    op = _Batched(nufft, maps.shape[0]) @ Coils(maps)
    if weights is not None:
        weights = torch.as_tensor(weights)
        op = Diagonal(torch.sqrt(weights), ishape=op.oshape) @ op
    return op


class _Batched(Linop):
    """Apply ``op`` independently along one extra leading axis of size ``n``."""

    opname = "batched"

    def __init__(self, op: Linop, n: int):
        super().__init__((n,) + op.ishape, (n,) + op.oshape)
        self.op = op
        self.n = int(n)

    @property
    def children(self):
        return (self.op,)

    def _with_children(self, children):
        (op,) = children
        return _Batched(op, self.n)

    @property
    def has_fast_normal(self):
        return self.op.has_fast_normal

    def _attrs(self):
        return {"n": self.n}

    def _apply(self, x):
        return self.op._apply(x)

    def _adjoint(self, y):
        return self.op._adjoint(y)

    def _normal(self, x):
        return self.op._normal(x)


def TimeSegmented(
    encoding: Linop, image_factors: torch.Tensor, sample_factors: torch.Tensor
) -> Linop:
    """Time-segmented model ``sum_l D_l @ encoding @ C_l``.

    This is the usual off-resonance approximation
    ``exp(-1j * w(r) * t) ~ sum_l b_l(t) * c_l(r)``.

    Parameters
    ----------
    encoding : Linop
        Shared encoding operator; the same instance is used in every term.
    image_factors : torch.Tensor
        ``(segments, *encoding.ishape)`` spatial factors ``c_l``.
    sample_factors : torch.Tensor
        ``(segments, ...)`` temporal factors ``b_l`` that broadcast against
        ``encoding.oshape``.
    """
    terms = []
    for c, b in zip(image_factors, sample_factors, strict=False):
        terms.append(
            Diagonal(b, ishape=encoding.oshape)
            @ encoding
            @ Diagonal(c, ishape=encoding.ishape)
        )
    out = terms[0]
    for t in terms[1:]:
        out = out + t
    return out
