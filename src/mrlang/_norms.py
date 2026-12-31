"""How large an operator can make an image, from its weights alone.

The largest eigenvalue of ``A^H A`` sets the step of a proximal gradient method, and
finding it takes a dozen products.  It is never above the squared norms of the factors
of ``A`` one times the other, which one look at the weights tells: for a Cartesian
encoding the largest weight of a sample times the largest sum of squares of the coils in
a voxel.  Where the maps are normalized and the centre is sampled that is the eigenvalue
itself but for a thousandth, as any smooth image shows.
"""

from __future__ import annotations

import math

import torch

from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Multiply,
    Pad,
    RealPart,
    Sampling,
    _once,
    as_given,
)
from ._rewrite import _plain
from ._shape import Permute, Reshape


def above(op) -> float:
    """What no singular value of ``op`` is above, or zero where that is not told.  The
    operator of a few places after others may have that of the whole."""
    if not isinstance(op, LinearOperator):
        return 0.0
    if (whole := op.__dict__.get("_above")) is not None:
        return whole
    factors = [_plain(f)[0] for f in op._factors()]
    if any(type(f) not in _KEEP + _WEIGH for f in factors):
        return 0.0
    found, known = 1.0, {}
    for f in factors:
        if type(f) in _WEIGH:
            name = id(f.__dict__)  # an operator and its adjoint
            if name not in known:
                known[name] = _largest(f)
            found *= known[name]
    return found if math.isfinite(found) else 0.0


#: None of these makes an image longer.
_KEEP = (FFT, Pad, Permute, Reshape)
_WEIGH = (Multiply, Diagonal, Sampling, Coils, RealPart)


def _largest(f) -> float:
    """The norm of a multiplication: over the entries of its input, of the weights that
    one of them meets in the output.  One coil at a time, in one real image."""
    if isinstance(f, RealPart):  # it may multiply the real parts, and passes the rest
        w = f.scale
        return (
            max(1.0, math.sqrt(_most([torch.view_as_real(w)])))
            if w is not None
            else 1.0
        )
    w = _once(as_given(f).detach())
    if w.is_complex():
        w = torch.view_as_real(w)
    elif not f.pairs:
        w = w[..., None]
    # In front the output has axes that the input has not: the weights those from
    # `far` on, and one entry of them may stand for all along an axis.
    more = len(f.oshape) - len(f.ishape)
    far = len(f.oshape) - (w.dim() - 1)
    lead = max(0, more - far)
    many = zip(f.oshape[far:more], w.shape[:lead], strict=True)
    times = math.prod(f.oshape[: min(far, more)])
    times *= math.prod(n for n, own in many if own == 1)
    return math.sqrt(times * _most(w.reshape(-1, *w.shape[lead:]) if lead else [w]))


def _most(coils) -> float:
    """The largest sum over ``coils`` of the squares of their numbers along the last
    axis."""
    sums = _squares(coils)
    return float(sums.max()) if sums is not None and sums.numel() else 0.0


def _squares(coils) -> torch.Tensor | None:
    """Sum squared components over coils in a single real image."""
    sums = None
    for coil in coils:
        for part in coil.unbind(-1):
            part = part if part.dtype == torch.float64 else part.float()
            sums = part.square() if sums is None else sums.addcmul_(part, part)
    return sums
