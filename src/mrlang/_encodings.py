"""Ready-made encodings: the usual products, under one name.

They return ordinary products of the elementary operators, so everything that
works on those (``.H``, ``.N``, ``@``, ``plan()``) works on them.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ._linop import FFT, Coils, LinearOperator, Mix, Sampling
from ._nufft import NUFFT


def Sense(  # noqa: N802
    maps: torch.Tensor,
    image_shape: Sequence[int] | None = None,
    *,
    mask: torch.Tensor | None = None,
    traj: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    basis: torch.Tensor | None = None,
    storage: torch.dtype | None = None,
    **nufft,
) -> LinearOperator:
    """Parallel-imaging encoding: image to every coil's k-space.

    Cartesian unless ``traj`` is given:

    =====================  ===============================================
    ``mask``               ``Sampling(mask) @ FFT @ Coils(maps)``
    ``mask``, ``basis``    ``Sampling(mask) @ Mix(basis) @ FFT @ Coils(maps)``
    ``traj``               ``NUFFT(traj) @ Coils(maps)``
    ``traj``, ``basis``    ``NUFFT(traj, basis=basis) @ Coils(maps)``
    =====================  ===============================================

    Parameters
    ----------
    maps : tensor ``(coils, [z,] y, x)``
        Coil sensitivities.
    image_shape : tuple, optional
        Defaults to the maps' ``([z,] y, x)``, or ``(coefficients, [z,] y, x)``
        with a basis.  Leading axes (echoes, frames) share the maps.
    mask : tensor broadcasting over one coil's k-space, optional
        ``([frames,] [z,] y, x)``, one where a sample was acquired.
    traj : tensor ``(*samples, ndim)``, optional
        Trajectory in grid units, as for ``NUFFT``; with a basis,
        ``(frames, *samples, ndim)``.
    weights : tensor broadcasting over the samples, optional
        With ``traj``: applied on the forward, conjugated on the adjoint.
    basis : tensor ``(coefficients, frames)``, optional
        Temporal basis, laid out as in bartorch.  The unknowns are then
        coefficient images, and the normal operator never forms the frames.
    storage : ``torch.bfloat16``, optional
        Keeps the maps in half the memory; see ``Multiply``.
    **nufft
        Further options of ``NUFFT`` (``tolerance``, ``toeplitz``, ...).
    """
    if maps.dim() not in (3, 4):
        raise ValueError(
            f"maps are (coils, y, x) or (coils, z, y, x), not {tuple(maps.shape)}"
        )
    coils, spatial = maps.shape[0], tuple(maps.shape[1:])
    if basis is not None and basis.dim() != 2:
        raise ValueError(f"a basis is (coefficients, frames), not {tuple(basis.shape)}")
    if image_shape is None:
        image_shape = spatial if basis is None else (basis.shape[0], *spatial)
    image_shape = tuple(image_shape)
    if image_shape[-len(spatial) :] != spatial:
        raise ValueError(f"maps over {spatial} do not cover an image of {image_shape}")
    if basis is not None and image_shape != (basis.shape[0], *spatial):
        raise ValueError(
            f"with {basis.shape[0]} coefficients the image is {(basis.shape[0], *spatial)}, "  # noqa: E501
            f"not {image_shape}"
        )
    C = Coils(maps, image_shape, storage=storage)
    if traj is not None:
        if mask is not None:
            raise ValueError("a trajectory takes weights, not a mask")
        if traj.shape[-1] != len(spatial):
            raise ValueError(
                f"a trajectory with {traj.shape[-1]} coordinates does not sample maps over {spatial}"  # noqa: E501
            )
        return NUFFT(traj, C.oshape, weights=weights, basis=basis, **nufft) @ C
    if weights is not None or nufft:
        extra = ["weights"] * (weights is not None) + sorted(nufft)
        raise ValueError(f"{', '.join(extra)}: only for a trajectory (traj=...)")
    rank = len(C.oshape)
    A = FFT(C.oshape, axes=range(rank - len(spatial), rank)) @ C
    if basis is not None:
        A = Mix(basis.T, (coils, *image_shape), axis=1) @ A
    return A if mask is None else Sampling(mask, A.oshape) @ A
