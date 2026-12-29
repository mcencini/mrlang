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
    grid, active, enabled, w = _faces(field, weights, axes, spacing, boundary, active)
    # Omit invalid data before arithmetic. Multiplying by zero would
    # propagate NaNs from inactive voxels and closed-face coefficients.
    clean = torch.where(active, field, 0)
    g = torch.where(enabled, grid.gradient(clean), 0)
    if cubic:
        w = w + (g.conj() * g).real
    result = grid.gradient(w * g, adjoint=True)
    return torch.where(active, result, 0)


def _faces(field, weights, axes, spacing, boundary, active):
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
    return grid, active, enabled, torch.where(enabled, weights, 0)


def _diffusion(grid, x, weights):
    return grid.gradient(weights * grid.gradient(x), adjoint=True)


def face_equilibrium(
    load: torch.Tensor,
    weights: torch.Tensor,
    *,
    axes: Sequence[int],
    spacing: Sequence[float] | torch.Tensor,
    boundary: Sequence[str],
    shift: torch.Tensor,
    iters: int,
    tol: float,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve (D.H W D + shift I)u = masked load with zero inactive response.

    The mask is fixed. Conductivities on enabled faces must be finite and
    nonnegative. Derivatives target the linear equilibrium, with convergence
    checked on the primal, tangent and adjoint solves. Optional prescribed
    sites remain connected but take fixed Dirichlet data from values.
    """
    from . import _grid_equilibrium
    from ._differences import _AllValid

    _grid_equilibrium.check(load, shift, iters, tol)
    grid, active, _, w = _faces(load, weights, axes, spacing, boundary, active)
    if not bool(_AllValid.apply(torch.isfinite(w) & (w >= 0))):
        raise ValueError("need finite nonnegative conductivities on active faces")
    return _grid_equilibrium.solve(
        grid,
        load,
        (w,),
        _diffusion,
        shift,
        iters,
        tol,
        prescribed=prescribed,
        values=values,
        active=active,
    )
