"""Images whose phase is known, which is what partial Fourier rests on.

``RealImage`` is the constraint as part of an encoding, BART's real-value
constraint (``pics -c``, src/pics.c, with ``linop_zreal_create`` of
src/linops/someops.c) behind a phase map.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._linop import Diagonal, LinearOperator, RealPart
from ._shape import Reshape

__all__ = ["RealImage"]


def RealImage(  # noqa: N802  (it is a constructor)
    phase: torch.Tensor | None, image_shape: Sequence[int] | None = None
) -> LinearOperator:
    """A real image times a known ``phase``: ``phase * Re(x)``, a factor for
    the image side of any encoding::

        P = mr.RealImage(phase)
        E = mr.Sense(maps, mask=mask) @ P       # or mr.Sense(..., phase=phase)
        x = mr.cg(E.N, E.H(y), lam=1e-3)        # real
        image = P(x)

    A k-space line then says as much about its mirror image, so partial
    Fourier data determine the image, together with coils, simultaneous slices,
    a basis with real coefficients, and any prior (which sees the real image).

    ``phase`` has unit magnitude and is ``image_shape`` or its last axes, the
    other ones sharing it.  A gradient reaches it.  None is a real image as it stands,
    such as a map of the susceptibility.

    Like ``RealPart`` it is linear over the real numbers only, and its adjoint,
    ``Re(conj(phase) * x)``, is the one for the inner product ``Re <a, b>``, as
    solvers and gradients use it.  ``P @ P.H`` is the projection onto the images
    of that phase, which ``mr.pocs`` takes.
    """
    if phase is None:
        if image_shape is None:
            raise ValueError("a real image without a phase needs its shape")
        return RealPart(image_shape, image_shape[0])
    shape = tuple(phase.shape if image_shape is None else image_shape)
    trail = tuple(phase.shape)
    lead = shape[: len(shape) - len(trail)]
    if not trail or shape[len(lead) :] != trail:
        raise ValueError(f"a phase over {trail} for an image of {shape}")
    if phase.requires_grad or len(trail) > 3:
        return Diagonal(phase, shape) @ RealPart(shape, shape[0])
    # One pass, with the phase as the scale of the real part: that is over the
    # axes after the first, which stands for all the leading ones.
    flat = (math.prod(lead), *trail)
    real = RealPart(flat, flat[0], phase)
    if flat == shape:
        return real
    return Reshape(shape, flat) @ real @ Reshape(flat, shape)
