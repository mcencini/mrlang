"""Weights that come from an image or from what a solve leaves over.

``smooth_where`` is the gradient mask of morphology enabled dipole inversion (Liu et
al., Magn Reson Med 2011; 66:777-783): no smoothing across the edges of an anatomical
image.
``reweighted`` is iteratively reweighted least squares (Holland and Welsch, Commun Stat
Theory Methods 1977; 6:813-827), with weights for each sample or for groups of them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import torch

from ._linop import Diagonal, Gradient

_AT_ONCE = 1 << 22  # samples, whose sizes are worked out together


def smooth_where(
    image: torch.Tensor,
    axes: int | Sequence[int],
    edges: float = 0.3,
    *,
    mask: torch.Tensor | None = None,
    isotropic: bool = True,
) -> torch.Tensor:
    """Where an image may be smoothed that has its edges where ``image`` has them: false
    at the largest differences of ``image`` between neighbours along ``axes``, the part
    ``edges`` of all or of those within ``mask``.  For ``mr.priors.TotalVariation``::

        where = tools.smooth_where(magnitude, (0, 1, 2), mask=brain)
        prior = mr.priors.TotalVariation((0, 1, 2), 1e-3, where=where)

    With ``isotropic=False``, here and there, each direction has its own edges, as in
    MEDI: the result is ``(len(axes), *image.shape)``.
    """
    if not 0.0 <= edges <= 1.0:
        raise ValueError(f"edges: a part of all differences, 0 to 1, not {edges}")
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    image = image.detach()
    size = Gradient(image.shape, axes)(image).abs()
    if isotropic:
        size = torch.linalg.vector_norm(size, dim=0)
    seen = size[mask.expand(size.shape)] if mask is not None else size.reshape(-1)
    smooth = seen.numel() - round(edges * seen.numel())
    if smooth < 1:
        return torch.zeros(size.shape, dtype=torch.bool, device=size.device)
    return size <= seen.kthvalue(smooth).values


@dataclasses.dataclass(frozen=True)
class Reweighted:
    """``x``, and the ``weights`` from 0 to 1 that its last solve gave the samples."""

    x: torch.Tensor
    weights: torch.Tensor


def _sizes(A, x, y: torch.Tensor, joint: tuple[int, ...]) -> torch.Tensor:
    """``|A x - y|``, or its root mean square along ``joint``, axes of size 1 then."""
    r = A(x).sub_(y)
    if joint:
        many = 1
        for a in joint:
            many *= r.shape[a]
        norm = torch.linalg.vector_norm(r, dim=joint, keepdim=True)
        return norm.mul_(many**-0.5)
    out = torch.empty(r.shape, dtype=r.real.dtype, device=r.device)
    parts = r.reshape(-1).split(_AT_ONCE), out.view(-1).split(_AT_ONCE)
    for a, b in zip(*parts, strict=True):
        torch.abs(a, out=b)
    return out


def huber(size: torch.Tensor) -> torch.Tensor:
    """The weights of Huber's loss: 1 for sizes up to 1, and beyond as much less as
    the size is larger, so that the loss grows like it and not like its square."""
    return size.clamp_(min=1.0).reciprocal_()


def reweighted(
    solve: Callable,
    A,
    y: torch.Tensor,
    x0: torch.Tensor | None = None,
    *,
    turns: int = 4,
    limit: float = 2.0,
    joint_axes: int | Sequence[int] = (),
    weight: Callable[[torch.Tensor], torch.Tensor] = huber,
) -> Reweighted:
    """Solves again and again, with less weight for samples that did not fit: spikes,
    shots during which the patient moved, voxels whose phase was unwrapped wrongly.

    ``solve(A, y, x)`` is any solve, linear or not, from ``x`` on, which is None in the
    first turn without ``x0``::

        def solve(A, y, x):
            return mr.fista(A.N, A.H(y), prior, x0=x, iters=30)

        fit = tools.reweighted(solve, A, y, joint_axes=(0, 3))   # a weight a line

    It gets ``A`` and ``y`` times the roots of the weights.  Samples along
    ``joint_axes`` have one weight, by their root mean square.  A weight is
    ``weight(size)`` of the misfit's size over its limit, ``limit`` times the median of
    all sizes but those of samples that are zero.  Huber's ``weight`` has one solution
    for a linear ``A`` and a convex prior; one of your own may leave samples out
    altogether, such as ``lambda s: (s < 1).float()``.
    """
    joint = (joint_axes,) if isinstance(joint_axes, int) else tuple(joint_axes)
    joint = tuple(sorted({a % y.dim() for a in joint}))
    if turns < 1:
        raise ValueError("reweighted: at least one turn")
    x = x0
    w = None
    if x is None:
        x, turns = solve(A, y, None), turns - 1
    for _ in range(turns):
        w = _weights(A, x, y, joint, limit, weight)
        root = w.sqrt()
        x = solve(Diagonal(root, tuple(y.shape)) @ A, root * y, x)
    if w is None:
        shape = [1 if a in joint else n for a, n in enumerate(y.shape)]
        w = torch.ones(shape, dtype=y.real.dtype, device=y.device)
    return Reweighted(x, w)


def _weights(A, x, y, joint, limit: float, weight: Callable) -> torch.Tensor:
    size = _sizes(A, x, y, joint)
    some = size[size > 0]
    if not some.numel():
        return torch.ones_like(size)
    least = torch.finfo(size.dtype).tiny
    return weight(size.div_(some.median().mul_(limit).clamp_(min=least)))
