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


def _restricted_diffusion(grid, x, weights, free):
    # Project both sides to preserve self-adjointness.
    return free * _diffusion(grid, free * x, weights)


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
    if prescribed is not None or values is not None:
        if (
            not isinstance(prescribed, torch.Tensor)
            or prescribed.dtype != torch.bool
            or prescribed.device != load.device
            or prescribed.layout != torch.strided
            or prescribed.shape != load.shape
            or not bool(_AllValid.apply(~prescribed | active))
        ):
            raise ValueError("prescribed must be a boolean subset of active sites")
        if (
            not isinstance(values, torch.Tensor)
            or values.dtype != load.dtype
            or values.device != load.device
            or values.layout != torch.strided
            or values.shape != load.shape
        ):
            raise TypeError("Dirichlet values must match the load")
        lift = torch.where(prescribed, values, 0)
        if not bool(_AllValid.apply(torch.isfinite(lift))):
            raise ValueError("need finite values at prescribed sites")
        free = active & ~prescribed
        rhs = torch.where(free, load - _diffusion(grid, lift, w), 0)
        correction = _grid_equilibrium.solve(
            grid, rhs, (w, free.float()), _restricted_diffusion, shift, iters, tol
        )
        return torch.where(free, correction, lift)

    # Keep the shift on inactive sites. Their incident faces have zero
    # weight and their right side vanishes, so the full system stays SPD.
    rhs = torch.where(active, load, 0)
    return _grid_equilibrium.solve(grid, rhs, (w,), _diffusion, shift, iters, tol)
