"""Finite-strain materials on the internal CPU grid."""

from __future__ import annotations

import math

import torch

from ._differences import _AllValid
from ._elasticity import _anisotropic_law, _check_eigenstrain, _lame, _material
from ._vector_differences import GridDifferences


def stvk(
    grid: GridDifferences,
    u: torch.Tensor,
    lam: torch.Tensor,
    mu: torch.Tensor,
    *,
    direction: torch.Tensor | None = None,
    eigenstrain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return energy, its displacement gradient and optionally its Hessian action.

    Real displacement components follow grid.axes. Lamé parameters are scalars
    or site fields. Optional eigenstrain is a stress-free Green strain in the
    packed symmetric-gradient convention. Energy uses unit site weights.
    This polynomial model allows inverted elements.
    """

    _lame(u, lam, mu)

    def material(e, eye):
        trace = e.diagonal(dim1=-2, dim2=-1).sum(-1)
        return (lam * trace)[..., None, None] * eye + 2 * mu[..., None, None] * e

    return _green(grid, u, material, direction, eigenstrain)


def anisotropic_stvk(
    grid: GridDifferences,
    u: torch.Tensor,
    stiffness: torch.Tensor,
    *,
    direction: torch.Tensor | None = None,
    eigenstrain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """St Venant–Kirchhoff energy, force and optional tangent for a symmetric law.

    The upper triangle of the shared or sitewise stiffness follows the
    same packed strain convention as small-strain anisotropic elasticity.
    Components are in the reference frame. Stability is up to the caller.
    """
    _material(grid, u, stiffness)

    def material(e, _eye):
        packed = torch.stack(
            [
                e[..., i, j] if i == j else (e[..., i, j] + e[..., j, i]) / math.sqrt(2)
                for i, j in grid.pairs
            ]
        )
        return _unpack(grid, _anisotropic_law(grid, packed, stiffness))

    return _green(grid, u, material, direction, eigenstrain)


def _green(grid, u, material, direction, eigenstrain):
    if eigenstrain is not None:
        _check_eigenstrain(grid, u, eigenstrain)

    def law(g, df, eye):
        # Adding a tiny extension to the identity first can erase it.
        strain = (g + g.mT + g.mT @ g) / 2
        if eigenstrain is not None:
            strain = strain - _unpack(grid, eigenstrain)
        f = eye + g
        stress = material(strain, eye)
        energy = (strain * stress).sum() / 2
        tangent = None
        if df is not None:
            cross = f.mT @ df
            de = (cross + cross.mT) / 2
            # Both geometric and material contributions to the first Piola stress.
            tangent = df @ stress + f @ material(de, eye)
        return energy, f @ stress, tangent

    return _apply(grid, u, direction, law)


def _unpack(grid, packed):
    n = len(grid.axes)
    entries = {}
    for value, (i, j) in zip(packed, grid.pairs, strict=True):
        entries[i, j] = entries[j, i] = value if i == j else value / math.sqrt(2)
    return torch.stack(
        [entries[i, j] for i in range(n) for j in range(n)], dim=-1
    ).unflatten(-1, (n, n))


def neo_hookean(
    grid: GridDifferences,
    u: torch.Tensor,
    lam: torch.Tensor,
    mu: torch.Tensor,
    *,
    direction: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compressible log-J model with the same return convention as stvk.

    Every deformation gradient must have positive determinant, including
    boundary sites and sites with zero moduli.
    """

    _lame(u, lam, mu)

    def law(g, df, eye):
        return _neo_hookean(eye + g, df, lam, mu, eye)

    return _apply(grid, u, direction, law)


def _apply(grid, u, direction, law):
    if u.dtype not in (torch.float32, torch.float64):
        raise TypeError("displacement must be real f32 or f64")
    grid._check(u, len(grid.axes))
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

    g = jac(u)
    df = None if direction is None else jac(direction)
    energy, stress, tangent = law(g, df, eye)
    return energy, pull(stress), None if tangent is None else pull(tangent)


def _neo_hookean(f, df, lam, mu, eye):
    sign, log_j = torch.linalg.slogdet(f)
    if not bool(_AllValid.apply((sign > 0) & torch.isfinite(log_j))):
        raise ValueError("deformation must have positive determinant and finite log-J")
    norm = f.square().sum((-2, -1))
    energy = (mu * (norm - len(eye) - 2 * log_j) + lam * log_j.square()).sum() / 2
    inv_t = torch.linalg.inv(f).mT
    scale = (lam * log_j - mu)[..., None, None]
    stress = mu[..., None, None] * f + scale * inv_t
    tangent = None
    if df is not None:
        dlog = (inv_t * df).sum((-2, -1))
        dinv_t = -(inv_t @ df.mT @ inv_t)
        tangent = (
            mu[..., None, None] * df
            + (lam * dlog)[..., None, None] * inv_t
            + scale * dinv_t
        )
    return energy, stress, tangent
