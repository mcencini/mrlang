"""SENSE on a regular pattern, solved exactly.

Places of the image that fall on each other are the only ones a regular
pattern couples, so ``(A^H A + lambda) x = A^H y`` is a small system for each such
set, as many unknowns as the acceleration.  That is bartorch's
``SenseUnfolding`` (src/bartorch/apps/_unfold.py), which applies the inverse
to ``A^H y``.  Here the inverse goes into the maps:

    (A^H A + lambda)^-1 A^H  =  Coils(other maps).H @ FFT.H @ pattern

because the images of one coil at those places are one number times known
phases.  So an image costs one adjoint, and with ``_lattice`` a short one.
"""

from __future__ import annotations

import torch

from . import _lattice
from ._linop import FFT, Coils, LinearOperator, Sampling

#: Entries of the small systems solved at a time.
_ENTRIES = 1 << 22


def SenseUnfolding(  # noqa: N802
    maps: torch.Tensor, mask: torch.Tensor, lambda_: float
) -> LinearOperator:
    """The operator from k-space ``(coils, *grid)`` to the image that solves
    Tikhonov-regularised SENSE, ``(A^H A + lambda_) x = A^H y`` with
    ``A = mr.Sense(maps, mask=mask)``.

    The pattern has to be regular: every ``p``-th line, also shifted from
    line to line (CAIPIRINHA) if after all lines the shifts come round to a whole
    number of partitions.  Lines partial Fourier leaves out are taken as zeros,
    as in bartorch.  Else a ``ValueError``: ``mr.cg`` with ``A.N`` solves any
    pattern.

    maps : ``(coils, [z,] y, x)``.  The operator keeps as much memory again.
    mask : broadcasts over the grid.
    """
    grid = tuple(maps.shape[1:])
    if len(grid) not in (2, 3):
        raise ValueError(f"maps are (coils, [z,] y, x), not {tuple(maps.shape)}")
    F = FFT(maps.shape, range(1, len(grid) + 1))
    mask = torch.as_tensor(mask, device=maps.device)
    on = Sampling((mask != 0).float(), maps.shape)
    short = _lattice.short_of([on], F)
    if short is None or not short.found.together:
        raise ValueError(
            "the pattern is not regular on this grid, so its places do not come in "
            "small sets: solve with mr.cg(A.N, A.H(y), lam=lambda_)"
        )
    B = short.both()
    k = B.onto.shape[-1]
    axis = B.axis - 1  # of the grid
    # (falling together, places of the short grid): one index into the grid's
    # folded axes.
    size = grid[axis : axis + k]
    place = B.to_places[..., 0].long()
    if k == 2:
        place = place * size[1] + B.to_places[..., 1]
    place = place.flatten(1).to(maps.device)
    phases = B.phases.flatten().to(maps.device)
    # (coils, before, folded, after)
    flat = maps.to(torch.complex64).movedim(0, axis).flatten(axis + 1, axis + k)
    before = flat.shape[:axis]
    flat = flat.reshape(-1, maps.shape[0], *flat.shape[axis + 1 :]).flatten(3)
    out = torch.empty_like(flat)
    many, coils = place.shape[0], maps.shape[0]
    eye = lambda_ * torch.eye(many, dtype=flat.dtype, device=flat.device)
    entries = flat.shape[0] * flat.shape[3] * many * max(many, coils)
    step = max(1, _ENTRIES // entries)
    for start in range(0, place.shape[1], step):
        at = place[:, start : start + step]
        turn = phases[at]
        # (before, places, after, coils, falling together)
        b = (flat[:, :, at] * turn[..., None]).permute(0, 3, 4, 1, 2)
        solved = torch.linalg.solve(b.mH @ b + eye, b.mH).mH
        out[:, :, at] = (many * turn.conj()[..., None]) * solved.permute(0, 3, 4, 1, 2)
    out = out.reshape(*before, coils, *size, *grid[axis + k :]).movedim(axis, 0)
    return Coils(out.contiguous(), grid).H @ F.H @ on.H
