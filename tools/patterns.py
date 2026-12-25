"""Regular patterns of large EPI protocols, for the benches and the cost model."""

import torch


def lattice(shape, ry: int, rz: int, pf: float) -> torch.Tensor:
    """Every ``ry``-th line, at one partition in ``rz`` that moves on by a
    step a line (two for five bands, as in the multiband pattern), without the
    first lines where ``pf`` of them are sampled."""
    nz, ny = shape[:2]
    step = 2 if rz == 5 else 1
    first = ny - round(pf * ny)
    m = torch.zeros(nz, ny, dtype=torch.bool)
    for y in range(ny):
        if y >= first and (y - ny // 2) % ry == 0:
            start = nz // 2 + step * ((y - ny // 2) // ry)
            m[(torch.arange(nz) - start) % rz == 0, y] = True
    return m
