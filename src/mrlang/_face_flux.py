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
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Positive-sign D.H (w D x) on the active grid, optionally adding
    D.H (|D x|² D x). The cubic term acts separately on each oriented face.

    Channel k at p owns the face from p to p+1 along axes[k]. Weights
    are real and either per face or shared over the grid per direction.
    The boundary on each grid axis is periodic or closed. A missing
    endpoint closes the entire face. Only the mask is nondifferentiable.
    Optional factor B adds B.T B to the diagonal metric at each site.
    Its shape is (rows, channels) or (rows, channels, *grid).
    """
    grid, active, enabled, w = _faces(field, weights, axes, spacing, boundary, active)
    # Omit invalid data before arithmetic. Multiplying by zero would
    # propagate NaNs from inactive voxels and closed-face coefficients.
    clean = torch.where(active, field, 0)
    g = torch.where(enabled, grid.gradient(clean), 0)
    if cubic:
        w = w + (g.conj() * g).real
    flux = _flux(g, w, _factor(factor, w, enabled))
    result = grid.gradient(flux, adjoint=True)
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


def _factor(factor, weights, enabled):
    """Mask columns before mixing so both gradient and flux close at holes."""
    from ._differences import _AllValid

    if factor is None:
        return None
    if (
        not isinstance(factor, torch.Tensor)
        or factor.dtype != weights.dtype
        or factor.device != weights.device
        or factor.layout != torch.strided
    ):
        raise TypeError("factor must match the real face weights")
    if factor.ndim < 2 or not factor.shape[0]:
        raise ValueError("need a nonempty face factor")
    if factor.shape[1:] == weights.shape[:1]:
        factor = factor.reshape(*factor.shape, *([1] * (weights.ndim - 1)))
    elif factor.shape[1:] != weights.shape:
        raise ValueError(
            "factor must have shape (rows, channels) or (rows, channels, *grid)"
        )
    clean = torch.where(enabled[None], factor, 0)
    if not bool(_AllValid.apply(torch.isfinite(clean))):
        raise ValueError("need a finite factor on enabled faces")
    return clean


def _material(weights, factor, enabled):
    if factor is None:
        return (weights,)
    return weights, _factor(factor, weights, enabled)


def _mix(matrix, field):
    # Apply one row at a time, including to complex channels with real data.
    return torch.stack(
        [sum(c * x for c, x in zip(row, field, strict=True)) for row in matrix]
    )


def _flux(g, weights, factor=None):
    out = weights * g
    if factor is not None:
        out = out + _mix(factor.transpose(0, 1), _mix(factor, g))
    return out


def _diffusion(grid, x, weights, factor=None):
    return grid.gradient(_flux(grid.gradient(x), weights, factor), adjoint=True)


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
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve (D.H W D + shift I)u = masked load with zero inactive response.

    The mask is fixed. Conductivities on enabled faces must be finite and
    nonnegative. Derivatives target the linear equilibrium, with convergence
    checked on the primal, tangent and adjoint solves. Optional prescribed
    sites remain connected but take fixed Dirichlet data from values.
    Optional factor augments W as in face_diffusion.
    """
    from . import _grid_equilibrium
    from ._differences import _AllValid

    _grid_equilibrium.check(load, shift, iters, tol)
    grid, active, enabled, w = _faces(load, weights, axes, spacing, boundary, active)
    if not bool(_AllValid.apply(torch.isfinite(w) & (w >= 0))):
        raise ValueError("need finite nonnegative conductivities on active faces")
    return _grid_equilibrium.solve(
        grid,
        load,
        _material(w, factor, enabled),
        _diffusion,
        shift,
        iters,
        tol,
        prescribed=prescribed,
        values=values,
        active=active,
    )


def dirichlet_poisson(
    load: torch.Tensor,
    weights: torch.Tensor,
    *,
    spacing: Sequence[float] | torch.Tensor,
    active: torch.Tensor,
    values: torch.Tensor,
    iters: int,
    tol: float,
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve unshifted D.H W D u = load inside a real masked CPU grid.

    Fix values on active sites with any missing axial neighbour, including
    beyond the array. Return zero outside. All axes participate, in order.
    Positive face conductivities connect every interior site to fixed data.
    Optional factor augments W as in face_diffusion. For harmonic
    background extension give zero load, unit weights and no factor.
    """
    from . import _grid_equilibrium
    from ._differences import _spacing

    _grid_equilibrium.check_load(load, iters, tol, real=True)
    if not load.ndim:
        raise ValueError("need a grid with at least one axis")
    _grid_equilibrium.check_mask(load, active)
    axes = tuple(range(load.ndim))
    h = _spacing(spacing, load.ndim, load.dtype)
    grid, active, enabled, w = _faces(
        load, weights, axes, h, ("closed",) * load.ndim, active
    )
    # Each free site has both incident faces in every direction. Walking
    # along any one axis must reach a fixed site before leaving the mask.
    free = active.clone()
    for a in axes:
        free = free & enabled[a] & enabled[a].roll(1, a)
    fixed = active & ~free
    _check_conductance(w, enabled, h)
    return _grid_equilibrium.solve(
        grid,
        load,
        _material(w, factor, enabled),
        _diffusion,
        None,
        iters,
        tol,
        prescribed=fixed,
        values=values,
        active=active,
    )


def _check_conductance(w, enabled, h):
    from ._differences import _AllValid

    scale = h.reshape((-1,) + (1,) * h.numel())
    strength = w / scale / scale
    tiny = torch.finfo(w.dtype).tiny
    if not bool(
        _AllValid.apply(
            ~enabled | (torch.isfinite(strength) & (strength >= tiny) & (w >= tiny))
        )
    ):
        raise ValueError("need positive normal-range face conductances")


def _check_anchors(active, enabled, fixed, diagonal):
    """Flood from anchors across positive edges, including periodic seams."""
    from ._differences import _AllValid

    reached = fixed | (diagonal >= torch.finfo(diagonal.dtype).tiny)
    while not bool(_AllValid.apply(~active | reached)):
        more = reached
        for axis, face in enumerate(enabled):
            more = (
                more | (reached & face).roll(1, axis) | (reached.roll(-1, axis) & face)
            )
        if bool(_AllValid.apply(more == reached)):
            raise ValueError(
                "unanchored component needs prescribed data or positive Robin rate"
            )
        reached = more


def mixed_poisson(
    load: torch.Tensor,
    weights: torch.Tensor,
    *,
    spacing: Sequence[float] | torch.Tensor,
    boundary: Sequence[str],
    active: torch.Tensor,
    iters: int,
    tol: float,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    flux: torch.Tensor | None = None,
    rate: torch.Tensor | None = None,
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unshifted real CPU diffusion with Dirichlet, Neumann and Robin data.

    On a free site's missing face, impose n.K grad(u) = flux - rate * u
    using that site's value. Each datum has shape (2, ndim) or (2, ndim,
    *grid), negative side first. Omitted data mean zero. Prescribed sites
    take values directly. Every active component needs an anchor.
    """
    from . import _grid_equilibrium
    from ._differences import _AllValid, _spacing

    _grid_equilibrium.check_load(load, iters, tol, real=True)
    if not load.ndim:
        raise ValueError("need a grid with at least one axis")
    _grid_equilibrium.check_mask(load, active)
    if prescribed is None and values is None:
        prescribed = torch.zeros_like(active)
        values = torch.zeros_like(load)
    _grid_equilibrium.check_mask(load, prescribed)
    h = _spacing(spacing, load.ndim, load.dtype)
    grid, active, enabled, w = _faces(
        load, weights, range(load.ndim), h, boundary, active
    )
    _check_conductance(w, enabled, h)
    incoming = torch.stack([face.roll(1, axis) for axis, face in enumerate(enabled)])
    exposed = (active & ~prescribed) & ~torch.stack((incoming, enabled))
    scale = h.reshape((-1,) + (1,) * load.ndim)

    def faces(data, *, nonnegative):
        if data is None:
            return torch.zeros_like(load)
        if (
            not isinstance(data, torch.Tensor)
            or data.device != load.device
            or data.dtype != load.dtype
            or data.layout != torch.strided
        ):
            raise TypeError("face data must match the load precision and device")
        if data.shape == (2, load.ndim):
            data = data.reshape(2, load.ndim, *([1] * load.ndim))
        elif data.shape != exposed.shape:
            raise ValueError("need (2, ndim) or (2, ndim, *grid) face data")
        selected = torch.where(exposed, data, 0)
        if nonnegative and not bool(_AllValid.apply(selected >= 0)):
            raise ValueError("need nonnegative Robin rates on exposed faces")
        total = (selected / scale).sum((0, 1))
        if not bool(_AllValid.apply(torch.isfinite(total))):
            raise ValueError("need finite scaled data on exposed faces")
        return total

    diagonal = faces(rate, nonnegative=True)
    rhs = load + faces(flux, nonnegative=False)
    _check_anchors(active, enabled, prescribed, diagonal)

    def action(geometry, x, diag, *material):
        return _diffusion(geometry, x, *material) + diag * x

    return _grid_equilibrium.solve(
        grid,
        rhs,
        (diagonal, *_material(w, factor, enabled)),
        action,
        None,
        iters,
        tol,
        prescribed=prescribed,
        values=values,
        active=active,
    )
