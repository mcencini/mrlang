"""Small-strain isotropic elasticity on the internal CPU grid."""

from __future__ import annotations

import torch

from ._stencil import _REAL
from ._vector_differences import GridDifferences


def elasticity(
    grid: GridDifferences, u: torch.Tensor, lam: torch.Tensor, mu: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed strain energy and the positive-sign stiffness action.

    Displacement channels follow grid.axes. Each real Lamé parameter is
    scalar or grid-shaped. The discrete inner product gives each site unit
    weight. Material stability is up to the caller.
    """
    for c in (lam, mu):
        if (
            c.device != u.device
            or c.layout != torch.strided
            or c.dtype != _REAL.get(u.dtype, u.dtype)
        ):
            raise TypeError(
                "Lamé parameters must match the field's real dtype and device"
            )
        if c.ndim and c.shape != u.shape[1:]:
            raise ValueError("Lamé parameters must be scalar or grid-shaped")

    strain = grid.symmetric_gradient(u)
    n = len(grid.axes)
    # The first n entries are the diagonal. The packed shear components
    # already include sqrt(2), so their product counts both off-diagonals.
    pressure = lam * strain[:n].sum(0)
    shear = 2 * mu * strain
    stress = torch.cat((shear[:n] + pressure, shear[n:]))
    energy = 0.5 * (strain.conj() * stress).real.sum()
    return energy, grid.symmetric_gradient(stress, adjoint=True)
