"""Finite-strain St Venant–Kirchhoff material on the internal CPU grid."""

from __future__ import annotations

import torch

from ._vector_differences import GridDifferences


def stvk(
    grid: GridDifferences,
    u: torch.Tensor,
    lam: torch.Tensor,
    mu: torch.Tensor,
    *,
    direction: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return energy, its displacement gradient and optionally its Hessian action.

    Real displacement components follow grid.axes. Lamé parameters are scalars
    or site fields. Energy uses unit site weights. This polynomial model does
    not enforce positive deformation determinants.
    """
    if u.dtype not in (torch.float32, torch.float64):
        raise TypeError("displacement must be real f32 or f64")
    grid._check(u, len(grid.axes))
    for c in (lam, mu):
        if c.device != u.device or c.layout != torch.strided or c.dtype != u.dtype:
            raise TypeError("Lamé parameters must match displacement dtype and device")
        if c.ndim and c.shape != u.shape[1:]:
            raise ValueError("Lamé parameters must be scalar or grid-shaped")
    if direction is not None and (
        direction.shape != u.shape
        or direction.dtype != u.dtype
        or direction.device != u.device
        or direction.layout != torch.strided
    ):
        raise ValueError("direction must match displacement")

    # Matrix axes last, with displacement components in rows.
    def jac(x):
        return torch.stack([grid.gradient(v) for v in x]).movedim((0, 1), (-2, -1))

    def pull(stress):
        rows = stress.movedim((-2, -1), (0, 1))
        return torch.stack([grid.gradient(row, adjoint=True) for row in rows])

    eye = torch.eye(len(grid.axes), dtype=u.dtype, device=u.device)

    def material(e):
        trace = e.diagonal(dim1=-2, dim2=-1).sum(-1)
        return (lam * trace)[..., None, None] * eye + 2 * mu[..., None, None] * e

    f = eye + jac(u)
    strain = (f.mT @ f - eye) / 2
    stress = material(strain)
    energy = (strain * stress).sum() / 2
    residual = pull(f @ stress)
    tangent = None
    if direction is not None:
        df = jac(direction)
        cross = f.mT @ df
        de = (cross + cross.mT) / 2
        # Both geometric and material contributions to the first Piola stress.
        tangent = pull(df @ stress + f @ material(de))
    return energy, residual, tangent
