"""A phase or known time courses of every voxel, beside a temporal basis.

Where a voxel's signal is a basis times something that depends on the frame and on the
voxel, such as the phase of a field over echo times, each voxel has a basis of its own.
All of them lie close to one larger basis, so the encoding is the one with that basis
behind a small matrix a voxel, a ``Blend``: the normal operator is still that of a few
coefficient images, and never forms the frames.
"""

from __future__ import annotations

import math

import torch

from . import _composed
from ._linop import Blend, LinearOperator, constant, recorded

MOST = 64  # images of the smaller side of a matrix in a pass (common/compose.h)
#: From how many of the frames on they are encoded as they are, not a basis of them.
NEARLY_ALL = 0.75


def _read(encoding):
    """The basis of an encoding made by ``Sense``, ``(coefficients, frames)`` in double
    precision on the host, and what makes it with another; None where it has none."""
    held = encoding.__dict__.get("_basis")
    if held is None or recorded(held[0]) or len(held[0]) > MOST:
        return None
    if getattr(held[1], "dtype", None) == torch.complex128:
        return None  # the passes are in single precision
    if _composed._library(encoding_device(held[1])) is None:
        return None
    basis = held[0].detach().cpu()
    return basis.to(torch.complex128 if basis.is_complex() else torch.float64)


def encoding_device(maps) -> torch.device:
    return (maps.kernels if hasattr(maps, "kernels") else maps).device


def _with(encoding, basis: torch.Tensor | None, frames: int) -> LinearOperator:
    """The encoding with ``basis`` ``(J, frames)`` instead; None: the frames."""
    from ._encodings import Sense

    _, maps, given = encoding._basis
    rest = tuple(encoding.ishape[1:])
    if basis is None:
        if given["traj"] is None and given["positions"] is None:
            return Sense(maps, (frames, *rest), **given)
        return Sense(maps, (frames, *rest), basis=(None,), **given)
    kind = torch.complex64 if basis.is_complex() else torch.float32
    basis = basis.to(encoding_device(maps), kind).contiguous()
    return Sense(maps, (len(basis), *rest), basis=basis, **given)


def _as_frames(encoding, count: int, frames: int) -> bool:
    """Whether the frames are encoded as they are, instead of ``count`` images."""
    if encoding._basis[2]["places"] is not None:
        return False  # one number for a place goes with a basis alone
    return count >= NEARLY_ALL * frames and frames <= MOST


def _of_frames(values: torch.Tensor, samples: tuple) -> torch.Tensor | None:
    """``(..., *samples)`` of one coil, whose first axis is that of the frames, as
    ``(..., frames)``; None where a frame's samples differ, or a coil's."""
    lead = values.dim() - len(samples) if values.dim() > len(samples) else 0
    if values.dim() < len(samples) or lead > 1:
        return None
    try:
        values.expand(*values.shape[:lead], *samples)
    except RuntimeError:
        return None
    for axis in range(values.dim() - 1, lead, -1):
        one = values.narrow(axis, 0, 1)
        if values.shape[axis] > 1 and not torch.equal(values, one.expand_as(values)):
            return None
        values = one.squeeze(axis)
    return values.expand(*values.shape[:-1], samples[0])


def _of_places(values: torch.Tensor, image: tuple, lead: int) -> torch.Tensor | None:
    """``values`` ``(..., *image)`` without the axis of the coefficients, and without
    axes in front along which it is the same; None where the coefficients differ."""
    behind = values.dim() - lead
    if behind == len(image) + 1:
        if values.shape[lead] != 1:
            return None
        values = values.squeeze(lead)
    elif behind > len(image) + 1:
        return None
    while values.dim() > lead + 1 and values.shape[lead] == 1:
        values = values.squeeze(lead)
    size = values.dim() - lead
    try:
        return values.expand(*values.shape[:lead], *image[len(image) - size :])
    except RuntimeError:
        return None


def _shared(signals: torch.Tensor, tolerance: float) -> torch.Tensor:
    """The fewest orthonormal rows ``(J, frames)`` in which every row of ``signals``
    ``(n, frames)`` is within ``tolerance`` of the largest of their numbers."""
    gram = signals.mT @ signals.conj()
    _, vectors = torch.linalg.eigh(gram)
    U = vectors.flip(1).mT
    most, left = tolerance * float(signals.abs().max()), signals.clone()

    for count in range(1, len(U) + 1):
        u = U[count - 1]
        left -= (left @ u.conj())[:, None] * u
        if float(left.abs().max()) <= most:
            break
    return U[:count]


def of_field(encoding, field, times, mask, tolerance: float) -> LinearOperator | None:
    """``encoding`` of an image that turns by ``exp(2 pi i field times)``, for times
    that depend on the frame of its basis alone; None where it is not that."""
    basis = _read(encoding)
    if basis is None:
        return None
    K, frames = basis.shape
    times = _of_frames(torch.as_tensor(times), tuple(encoding.oshape[1:]))
    image = tuple(encoding.ishape[1:])
    field = _of_places(torch.as_tensor(field), image, 0)
    if times is None or field is None:
        return None
    times = times.to("cpu", torch.float64)
    inside = field
    if mask is not None:
        mask = _of_places(torch.as_tensor(mask).to(field.device) != 0, image, 0)
        if mask is None:
            return None
        both = torch.broadcast_tensors(field, mask)
        inside = both[0][both[1]]
    if not inside.numel():
        return None
    low, high = float(inside.min()), float(inside.max())
    middle, half = (low + high) / 2, (high - low) / 2
    # The nodes are so close that the cubic between four, off by 0.0234 (turn)^4 of a
    # phase, stays well within the tolerance.
    turn = (max(tolerance, 1e-6) / 10 / 0.0234) ** 0.25
    whole = 2 * math.pi * half * float(times.abs().max())
    cells = max(4, math.ceil(2 * whole / turn))
    step = max(2 * half / cells, 1e-6 * max(1.0, abs(middle)))
    # One more at each end, so that every place has two on both sides.
    at = (torch.arange(cells + 3, dtype=torch.float64) - 1 - cells / 2) * step
    angle = 2 * math.pi * at[:, None] * times
    turns = torch.polar(torch.ones_like(angle), angle)
    # (nodes, K, frames): the signals of voxels at the nodes, turned by the middle.
    signals = turns[:, None] * basis
    flat = signals[1:-1].flatten(0, 1)
    if not basis.is_complex():
        # As many fields above the middle as below: the span has a real basis, and the
        # encoding's normal operator real functions.
        flat = torch.cat([flat.real, flat.imag])
    U = _shared(flat, tolerance)
    centre = torch.polar(torch.ones_like(times), 2 * math.pi * middle * times)
    if _as_frames(encoding, len(U), frames):
        nodes, E = signals * centre, _with(encoding, None, frames)
    elif len(U) > MOST:
        return None
    else:
        nodes = signals @ U.mH.to(signals.dtype)
        plain = bool((centre - 1).abs().max() < 1e-12) and not U.is_complex()
        E = _with(encoding, U if plain else U * centre, frames)
    device = encoding_device(encoding._basis[1])
    field = field.to(device, torch.float32).contiguous()
    first = middle + float(at[0])
    return E @ Blend(nodes.mT, (K, *image), field=field, first=first, step=step)


def of_segments(encoding, b, c) -> LinearOperator | None:
    """``sum_l diag(b_l) encoding diag(c_l)`` for ``b`` that depends on the frame of the
    encoding's basis alone; None where it is not that."""
    basis = _read(encoding)
    if basis is None or recorded(b, c):
        return None
    K, frames = basis.shape
    samples = tuple(encoding.oshape[1:])
    b = constant(b)
    if b.dim() <= len(samples):  # its first axis is that of the terms, always
        b = b.reshape(len(b), *(1,) * (len(samples) + 1 - b.dim()), *b.shape[1:])
    b = _of_frames(b, samples)
    image = tuple(encoding.ishape[1:])
    c = _of_places(constant(c), image, 1)
    if b is None or c is None:
        return None
    b = b.to("cpu", torch.complex128)
    signals = b[:, None] * basis
    size = c.abs().flatten(1).amax(1).to("cpu", torch.float64)
    U = _shared((size[:, None, None] * signals).flatten(0, 1), 1e-6)
    if _as_frames(encoding, len(U), frames):
        nodes, E = signals, _with(encoding, None, frames)
    elif len(U) > MOST:
        return None
    else:
        nodes, E = signals @ U.mH, _with(encoding, U, frames)
    device = encoding_device(encoding._basis[1])
    c = c.to(device, torch.complex64).resolve_conj().contiguous()
    return E @ Blend(nodes.mT, (K, *image), weights=c)
