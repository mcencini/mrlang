"""Finite differences on a uniformly spaced grid via the internal CPU stencil."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from numbers import Integral, Real

import torch

from ._stencil import _ELEMENT, _REAL, stencil


def _terms(axes, rank, scheme):
    """Integer offsets and dimensionless coefficients, before grid spacing."""
    if isinstance(axes, Integral):
        axes = (axes,)
    if len(axes) not in (1, 2):
        raise ValueError("specify one or two derivative axes")
    if any(isinstance(a, bool) or not -rank <= operator.index(a) < rank for a in axes):
        raise ValueError("derivative axis outside the field")
    axes = tuple(operator.index(a) % rank for a in axes)
    if scheme == "central":
        lo, hi = -1, 1
    elif scheme == "forward":
        lo, hi = 0, 1
    elif scheme == "backward":
        lo, hi = -1, 0
    else:
        raise ValueError("scheme must be central, forward or backward")

    def shift(a, d):
        return tuple(d if i == a else 0 for i in range(rank))

    a = axes[0]
    if len(axes) == 1:
        scale = 1 / (hi - lo)
        return axes, [shift(a, hi), shift(a, lo)], [scale, -scale]
    if a == axes[1]:
        # A centred second derivative uses neighbours one cell away.
        start = -1 if scheme == "central" else 2 * lo
        return axes, [shift(a, start + k) for k in range(3)], [1, -2, 1]
    b = axes[1]
    offsets = [
        tuple(i if d == a else j if d == b else 0 for d in range(rank))
        for i in (hi, lo)
        for j in (hi, lo)
    ]
    scale = 1 / (hi - lo) ** 2
    return axes, offsets, [scale, -scale, -scale, scale]


class _AllValid(torch.autograd.Function):
    """Reduce a boolean domain check over sites and any mapped batches."""

    @staticmethod
    def forward(valid):
        return valid.all()

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.mark_non_differentiable(output)

    @staticmethod
    def vmap(info, in_dims, valid):
        # Fold the current physical batch into the reduction. Re-entry
        # handles nested batches before the caller reads the scalar.
        return _AllValid.apply(valid), None


def _spacing(spacing, rank, dtype):
    if isinstance(spacing, torch.Tensor):
        if (
            spacing.device.type != "cpu"
            or spacing.layout != torch.strided
            or spacing.dtype != dtype
        ):
            raise TypeError("spacing must match the field's real CPU dtype")
        h = spacing
    else:
        if not all(isinstance(s, Real) and not isinstance(s, bool) for s in spacing):
            raise TypeError(
                "give real numbers or a single differentiable spacing tensor"
            )
        h = torch.tensor(spacing, dtype=dtype, device="cpu")
    if h.shape != (rank,) or not bool(_AllValid.apply(torch.isfinite(h) & (h > 0))):
        raise ValueError("give one positive finite spacing per field axis")
    return h


def difference(
    field: torch.Tensor,
    axes: int | Sequence[int],
    *,
    spacing: Sequence[float] | torch.Tensor,
    boundary: Sequence[str],
    scheme: str,
    coefficient: torch.Tensor | None = None,
    adjoint: bool = False,
) -> torch.Tensor:
    """Apply c D or its Euclidean adjoint D.H conj(c).

    One axis selects a first derivative. Two equal axes select a second
    derivative and two distinct axes a mixed derivative. The scheme is
    forward, backward or central. Extend the original grid once using
    periodic, zero or clamp on each axis, including for two-cell offsets.
    Spacing is constant along each axis. A scalar or field coefficient
    multiplies the derivative at the output point.
    """
    if field.device.type != "cpu" or field.layout != torch.strided:
        raise ValueError("differences need a strided CPU field")
    if field.dtype not in _ELEMENT:
        raise TypeError("use a real or complex f32/f64 field")
    axes, offsets, signs = _terms(axes, field.ndim, scheme)
    if len(boundary) != field.ndim or any(
        mode not in ("periodic", "zero", "clamp") for mode in boundary
    ):
        raise ValueError("choose periodic, zero or clamp per field axis")
    real = _REAL.get(field.dtype, field.dtype)
    h = _spacing(spacing, field.ndim, real)
    weights = h.new_tensor(signs)
    for a in axes:
        weights = weights / h[a]

    # Keep one coefficient field instead of a copy per stencil term.
    if coefficient is not None:
        if (
            coefficient.device.type != "cpu"
            or coefficient.layout != torch.strided
            or coefficient.dtype not in (real, field.dtype)
        ):
            raise TypeError("coefficient must match the field or its real component")
        if coefficient.ndim and coefficient.shape != field.shape:
            raise ValueError("coefficient must be scalar or match the grid")
        if adjoint:
            field = coefficient.conj() * field
    result = stencil(
        field,
        weights,
        offsets,
        periodic=[mode == "periodic" for mode in boundary],
        clamp=[mode == "clamp" for mode in boundary],
        adjoint=adjoint,
    )
    if coefficient is not None and not adjoint:
        return coefficient * result
    return result
