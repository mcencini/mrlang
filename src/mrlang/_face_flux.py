"""Conservative face diffusion using the internal CPU difference operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ._stencil import _REAL
from ._vector_differences import GridDifferences


def face_diffusion(
    field: torch.Tensor,
    weights: torch.Tensor,
    *,
    axes: Sequence[int],
    spacing: Sequence[float] | torch.Tensor,
    boundary: Sequence[str],
    active: torch.Tensor | None = None,
    cubic: bool = False,
) -> torch.Tensor:
    """Positive-sign D.H (w D x) on the active grid, optionally adding
    D.H (|D x|² D x). The cubic term acts separately on each oriented face.

    Channel k at p owns the face from p to p+1 along axes[k]. Weights
    are real and either per face or shared over the grid per direction.
    The boundary on each grid axis is periodic or closed. A missing
    endpoint closes the entire face. Only the mask is nondifferentiable.
    """
    if field.device.type != "cpu" or field.layout != torch.strided or not field.numel():
        raise ValueError("expected a nonempty strided CPU field")
    if len(boundary) != field.ndim or any(
        mode not in ("periodic", "closed") for mode in boundary
    ):
        raise ValueError("choose periodic or closed for each grid axis")
    grid = GridDifferences(
        axes,
        spacing=spacing,
        boundary=tuple("clamp" if mode == "closed" else mode for mode in boundary),
        scheme="forward",
    )
    channels = len(grid.axes)
    if (
        weights.device != field.device
        or weights.layout != torch.strided
        or weights.dtype != _REAL.get(field.dtype, field.dtype)
    ):
        raise TypeError("weights must match the field's real CPU dtype")
    if weights.shape == (channels,):
        weights = weights.reshape((channels,) + (1,) * field.ndim)
    elif weights.shape != (channels, *field.shape):
        raise ValueError("weights must have shape (channels,) or (channels, *grid)")
    if active is None:
        active = torch.ones_like(field, dtype=torch.bool)
    elif (
        active.device != field.device
        or active.layout != torch.strided
        or active.dtype != torch.bool
        or active.shape != field.shape
    ):
        raise ValueError("active must be a boolean CPU grid mask")

    faces = []
    for a in grid.axes:
        connected = active & active.roll(-1, a)
        if boundary[a] == "closed":
            connected.select(a, -1).fill_(False)
        faces.append(connected)
    enabled = torch.stack(faces)
    # Omit invalid data before arithmetic. Multiplying by zero would
    # propagate NaNs from inactive voxels and closed-face coefficients.
    clean = torch.where(active, field, 0)
    g = torch.where(enabled, grid.gradient(clean), 0)
    w = torch.where(enabled, weights, 0)
    if cubic:
        w = w + (g.conj() * g).real
    result = grid.gradient(w * g, adjoint=True)
    return torch.where(active, result, 0)
