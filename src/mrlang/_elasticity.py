"""Small-strain elasticity on the internal CPU grid."""

from __future__ import annotations

import torch

from ._cg_steps import cg_steps
from ._linop import LinearOperator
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


def anisotropic(
    grid: GridDifferences, u: torch.Tensor, stiffness: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed strain energy and stiffness action for a symmetric material.

    Supply the real upper triangle of the stiffness matrix in row order,
    shared or per grid site. Both matrix axes follow the symmetric gradient
    channels, including sqrt(2) shear scaling. No positivity is assumed.
    """
    strain, sigma = _stress(grid, u, stiffness)
    energy = 0.5 * (strain.conj() * sigma).real.sum()
    return energy, grid.symmetric_gradient(sigma, adjoint=True)


def _stress(grid, u, stiffness):
    grid._check(u, len(grid.axes))
    n = len(grid.pairs)
    count = n * (n + 1) // 2
    if stiffness.shape not in ((count,), (count, *u.shape[1:])):
        raise ValueError(f"expected {count} stiffness entries, shared or per site")
    if (
        stiffness.device != u.device
        or stiffness.layout != torch.strided
        or stiffness.dtype != _REAL.get(u.dtype, u.dtype)
    ):
        raise TypeError("stiffness must match the field's real dtype and device")

    strain = grid.symmetric_gradient(u)
    # Each off-diagonal entry contributes to both rows. Keep only the
    # stress channels, without expanding a spatial matrix or global Hessian.
    stress = [torch.zeros_like(s) for s in strain]
    k = 0
    for i in range(n):
        for j in range(i, n):
            c = stiffness[k]
            stress[i] = stress[i] + c * strain[j]
            if i != j:
                stress[j] = stress[j] + c * strain[i]
            k += 1
    return strain, torch.stack(stress)


class _Stiffness(LinearOperator):
    """Private adapter for cg_steps, which calls the action directly."""

    def __init__(self, grid, shape, stiffness):
        self.ishape = self.oshape = tuple(shape)
        self.grid = grid
        self.stiffness = stiffness

    def __call__(self, u):
        _, sigma = _stress(self.grid, u, self.stiffness)
        return self.grid.symmetric_gradient(sigma, adjoint=True)


def anisotropic_steps(
    grid: GridDifferences,
    load: torch.Tensor,
    stiffness: torch.Tensor,
    *,
    shift: float | torch.Tensor,
    iters: int,
    x0: torch.Tensor | None = None,
    checkpoint_every: int | None = None,
) -> torch.Tensor:
    """Differentiate exactly iters CG steps for (E.H C E + shift I)u = load.

    Supply a positive definite shifted system and one complex64 CPU load.
    The finite iterate includes dependence on the start and shift. The grid
    and coefficients must stay unchanged through checkpoint recomputation.
    """
    grid._check(load, len(grid.axes))
    return cg_steps(
        _Stiffness(grid, load.shape, stiffness),
        load,
        lam=shift,
        iters=iters,
        x0=x0,
        checkpoint_every=checkpoint_every,
    )
