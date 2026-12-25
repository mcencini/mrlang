"""Off-resonance in echo-planar imaging: every phase-encode line has its own time.

The image at line ``j`` is ``x exp(2 pi i f t_j)``.  Along the readout and across the
partitions (or the slices excited together) the encoding is what it was, so for a
coil and a place along the readout

    s[z, j] = sum_y exp(2 pi i f[z, y] t_j) exp(-2 pi i k_j y / n) m[z, y] x[z, y]

is one small matrix, lines by phase encodes, the same for all coils.  It is applied
as it stands, by the matrix products of PyTorch, without time segments and their
error.  In ``A^H A`` the transforms along the readout cancel, so a solve does all its
iterations for a few places along it, and then for the next (``_places``): the
matrices are made once and never held for the whole volume.

``A^H A``, 12 coils, 4 cores, ms and MiB: 5 x 136 x 156 with 59 lines 17 and 14, 40 x
270 x 310 with 68 lines 494 and 116; an iteration of conjugate gradients 7 and 202 ms.
Time segments of whole transforms took 746 ms at 5 x 136 x 156, 15 of them folded as
in ``_lattice._Bands`` some 65.
"""

from __future__ import annotations

import math

import torch

from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    _once,
    as_given,
)

#: Bytes of the matrices and maps of the places at hand, unless ``LEAST`` are more.
#: 4 cores, ms and MiB of 10 iterations: 5 x 136 x 156 with 8, 16 and 78 places 106
#: and 9, 127 and 16, 121 and 68; 4 x 240 x 240 with 4, 8, 16 and 40 397 and 9, 324
#: and 15, 284 and 26, 246 and 60; 40 x 270 x 310 with 1, 2, 4 and 8 4620 and 67, 4076
#: and 82, 3529 and 112, 3807 and 172.
TOGETHER = {"cpu": 8 << 20, "cuda": 256 << 20}
LEAST = 4


def _matrices(field: torch.Tensor, times: torch.Tensor, lines: torch.Tensor):
    """``(.., phase encodes, lines)``, for the field ``(.., phase encodes)``
    in Hz."""
    n = field.shape[-1]
    y = torch.arange(n, device=field.device) - n // 2
    turns = (y[:, None] * (lines - n // 2)) % n / -n  # without the whole turns
    angle = (field[..., None] * times).add_(turns)
    size = torch.full((), n**-0.5, device=field.device)
    return torch.polar(size.expand(angle.shape), angle.mul_(2 * math.pi))


def _period(times: torch.Tensor, lines: torch.Tensor) -> int | None:
    """After how many lines, 8 or a few more, the lines and their times go on as they
    began, but for one shift: with one shot always, with ``s`` after a multiple."""
    times, lines = times.to("cpu", torch.float64), lines.cpu()
    near = 1e-7 * float(times.abs().max())
    for p in range(8, 17):
        if len(lines) < 2 * p:
            return None
        moved, later = lines[p:] - lines[:-p], times[p:] - times[:-p]
        if bool((moved == moved[0]).all() and ((later - later[0]).abs() <= near).all()):
            return p
    return None


class Lines:
    """What every direction needs: the maps ``(coils, z, y, x)``, the field ``(z, y,
    x)``, the lines that were sampled and their times, and ``weights`` ``(z, lines)``:
    a mask over the partitions, or, for slices excited together (``added``), what
    each is multiplied by in their sum."""

    def __init__(self, maps, field, times, lines, weights, added: bool) -> None:
        self.maps, self.field, self.times = maps, field, times
        self.lines, self.weights, self.added = lines, weights, added
        self.coils, self.nz, self.ny, self.nx = maps.shape
        self.device = maps.device
        self.folded = None if added else self._regular()
        self.period = _period(times, lines)
        one = 8 * self.nz * self.ny * (len(lines) + 2 * self.coils)
        some = TOGETHER.get(self.device.type, 1 << 28) // one
        self.at_once = min(self.nx, max(LEAST, some))

    def _regular(self):
        """The partitions that fall on each other, where the mask is a lattice alike
        along them: how many are left, and the phases ``(z, lines)``."""
        w = self.weights.to("cpu", torch.float64)
        on, size = w != 0, w.amax(0)
        count, first = int(on[:, 0].sum()), on.int().argmax(0)
        z = torch.arange(self.nz)[:, None]
        if count == 0 or self.nz % count:
            return None
        spacing = self.nz // count
        if not torch.equal(w, ((z - first) % spacing == 0) * size):
            return None
        turns = (first - self.nz // 2) * (z - self.nz // 2) / self.nz
        size = (size * spacing**-0.5).expand(turns.shape)
        phases = torch.polar(size, -2 * math.pi * turns.double())
        return count, phases.to(self.device, torch.complex64)

    def places(self):
        """Where each few places start, and how many they are."""
        for at in range(0, self.nx, self.at_once):
            yield at, min(self.at_once, self.nx - at)

    def room(self, places: int, device) -> tuple:
        """Arrays for the maps and the matrices of so many places."""
        shapes = (self.coils, self.ny), (self.ny, len(self.lines))
        return tuple(
            torch.empty((places, self.nz, *s), dtype=torch.complex64, device=device)
            for s in shapes
        )

    def matrices(self, at: int, count: int, out=None) -> torch.Tensor:
        """Of a few places: ``(places, z, y, lines)``."""
        field = self.field.narrow(-1, at, count).permute(2, 0, 1).contiguous()
        many = len(self.lines)
        if out is None:
            out = torch.empty((*field.shape, many), dtype=torch.complex64)
            out = out.to(self.device)
        if self.period is None:
            return out.copy_(_matrices(field, self.times, self.lines))
        # Those of a period, and then as many again by one factor a row, a
        # multiplication for a sine and a cosine.
        done = self.period
        out[..., :done] = _matrices(field, self.times[:done], self.lines[:done])
        while done < many:
            more = min(done, many - done)
            time = self.times[done] - self.times[0]
            line = self.lines[done] - self.lines[0] + self.ny // 2
            by = _matrices(field, time[None], line[None]).mul_(self.ny**0.5)
            torch.mul(out[..., :more], by, out=out[..., done : done + more])
            done += more
        return out

    def bring(self, at: int, room: torch.Tensor) -> torch.Tensor:
        """The maps of the places from ``at`` on, ``(places, z, coils, y)``."""
        some = self.maps.narrow(-1, at, room.shape[0])
        for c, m in enumerate(some):
            room[:, :, c].copy_(m.permute(2, 0, 1))
        return room

    def there_and_back(self, v: torch.Tensor) -> torch.Tensor:
        """``v`` ``(places, z, coils, lines)`` of every partition to the samples, times
        the squared mask, and back."""
        if self.added:
            w = self.weights[:, None]
            return (v * w).sum(1, keepdim=True) * w.conj()
        if self.folded is None:
            F = FFT(tuple(v.shape), axes=(1,))
            K = Diagonal(self.weights.square()[:, None], tuple(v.shape))
            return F.H(K(F(v)))
        count, phases = self.folded
        phases = phases[:, None]
        v = (v * phases).unflatten(1, (self.nz // count, count))
        return v.sum(1, keepdim=True).expand_as(v).flatten(1, 2) * phases.conj()


def _to_lines(maps, G, x):
    """``(places, z, y)`` to ``(places, z, coils, lines)``."""
    seen = (maps * x[:, :, None]).flatten(0, 1)
    return torch.bmm(seen, G.flatten(0, 1)).view(*maps.shape[:3], -1)


def _from_lines(maps, G, v):
    """The adjoint of ``_to_lines``; ``v`` is written over."""
    # conj(conj(v) G^T) is v G^H without a conjugate copy of G.
    seen = torch.bmm(v.conj_physical_().flatten(0, 1), G.flatten(0, 1).mT)
    return (seen.view(maps.shape).mul_(maps)).sum(2).conj_physical_()


class LineTimes(LinearOperator):
    """The encoding: an image ``(z, y, x)`` to ``oshape``, the samples of every coil."""

    _native = True
    toeplitz = True

    def __init__(self, own: Lines, ishape, oshape) -> None:
        self.own, self.adjoint = own, False
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _normal(self) -> LinearOperator:
        if self.adjoint:
            return self._squared()
        return LineTimesNormal(self.own, self.ishape)

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        own = self.own
        there = x.device
        x = x.to(own.device)
        parts = 1 if own.added else own.nz
        # The samples of the lines, at every place along the readout.
        bank = x.new_empty((own.coils, parts, len(own.lines), own.nx))
        F = FFT(tuple(bank.shape[1:]), axes=(2,))
        if not own.added and own.nz > 1:
            F = FFT(F.ishape, axes=(0,)) @ F
        w = None if own.added else own.weights[..., None]
        got = x.new_zeros(self.oshape)
        if self.adjoint:
            samples = x.view(own.coils, parts, own.ny, own.nx)
            for c in range(own.coils):
                lines = samples[c][:, own.lines]
                bank[c] = F.H(lines if w is None else lines * w)
            image = got.view(own.nz, own.ny, own.nx)
        else:
            image = x.view(own.nz, own.ny, own.nx)
        phases = own.weights[:, None] if own.added else None
        room = own.room(own.at_once, own.device)
        for at, count in own.places():
            maps, G = own.bring(at, room[0][:count]), room[1][:count]
            own.matrices(at, count, G)
            here = bank.narrow(-1, at, count).permute(3, 1, 0, 2)
            some = image.narrow(-1, at, count).permute(2, 0, 1)
            if self.adjoint:
                v = here.clone(memory_format=torch.contiguous_format)
                v = v * phases.conj() if own.added else v
                some.copy_(_from_lines(maps, G, v))
            else:
                v = _to_lines(maps, G, some.contiguous())
                here.copy_((v * phases).sum(1, keepdim=True) if own.added else v)
        if not self.adjoint:
            samples = got.view(own.coils, parts, own.ny, own.nx)
            for c in range(own.coils):
                lines = F(bank[c])
                samples[c][:, own.lines] = lines if w is None else lines * w
        return got.to(there) if out is None else out.copy_(got)

    @property
    def _label(self) -> str:
        return "a matrix for every place along the readout, lines by phase encodes"

    def _name(self) -> str:
        return f"LineTimes{'.H' if self.adjoint else ''}"


class LineTimesNormal(LinearOperator):
    """``A^H A``, a few places along the readout at a time."""

    _native = True

    def __init__(self, own: Lines, ishape) -> None:
        self.own, self.ishape, self.oshape = own, tuple(ishape), tuple(ishape)
        if len(self.ishape) == 3:
            self._apart = Apart(own, self.ishape)

    def _reversed(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        own = self.own
        image = x.to(own.device).view(own.nz, own.ny, own.nx)
        got = torch.empty_like(image)
        room = own.room(own.at_once, own.device)
        for at, count in own.places():
            maps, G = own.bring(at, room[0][:count]), room[1][:count]
            own.matrices(at, count, G)
            v = _to_lines(
                maps, G, image.narrow(-1, at, count).permute(2, 0, 1).contiguous()
            )
            v = _from_lines(maps, G, own.there_and_back(v))
            got.narrow(-1, at, count).permute(2, 0, 1).copy_(v)
        got = got.view(self.oshape)
        return got.to(x.device) if out is None else out.copy_(got)

    @property
    def _label(self) -> str:
        return "a matrix for every place along the readout, lines by phase encodes"

    def _name(self) -> str:
        return "LineTimes.H @ LineTimes"


class _Few(LinearOperator):
    """``A^H A`` on the places of ``maps`` and ``matrices``."""

    _native = True

    def __init__(self, own: Lines, maps: torch.Tensor, matrices: torch.Tensor) -> None:
        self.own, self.maps, self.matrices = own, maps, matrices
        self.ishape = self.oshape = (len(self.maps), own.nz, own.ny)

    def _reversed(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        v = self.own.there_and_back(_to_lines(self.maps, self.matrices, x))
        got = _from_lines(self.maps, self.matrices, v)
        return got if out is None else out.copy_(got)

    def _name(self) -> str:
        return "LineTimes.H @ LineTimes"


class Apart:
    """The normal operator as ``_layout.Flat`` has one, for ``_places``: a solve does
    its iterations for a few places along the readout, and then for the next."""

    lead, count, kernels = 0, 1, None
    corner = 0  # not one of the planes that ``_layout.plan`` turns
    pairs = True  # no maps for C++ to copy: ``fill`` brings a part (``_native.py``)
    order = (2, 0, 1)
    #: As the whole volume makes the matrices anew every time.
    always = True

    def __init__(self, own: Lines, shape) -> None:
        self.own, self.shape, self.coils = own, tuple(shape), own.coils
        self.image = (own.nx, own.nz, own.ny)
        self.between, self.at_once = own.times, own.at_once

    def room(self, places: int, device) -> tuple:
        return self.own.room(places, device)

    def fill(self, room: tuple, first: int, phase=None) -> None:
        maps, G = room
        self.own.bring(first, maps)
        self.own.matrices(first, len(maps), G)
        if phase is not None:
            some = phase.reshape(self.shape).narrow(-1, first, len(maps))
            maps.mul_(some.permute(2, 0, 1)[:, :, None].to(maps.device))

    def around(self, room: tuple, _) -> LinearOperator:
        return _Few(self.own, *room)


def with_line_times(encoding, field, times) -> LinearOperator | None:
    """``encoding`` of an image with the phase ``exp(2 pi i f t)``, for ``times`` that
    depend on the phase-encode line alone; None where it is not a Cartesian encoding of
    whole lines."""
    factors = list(encoding._factors())
    if len(factors) > 1 and getattr(factors[0], "_view", False):
        factors = factors[1:]
    if type(factors[-1]) is not Coils or not 2 <= len(factors) <= 4:
        return None
    *before, F, C = factors
    if type(F) is not FFT or not F.centered or F._forward is not None or C.pairs:
        return None
    if any(getattr(f, "_live", None) is not None for f in (*before, C)):
        return None
    shape, rank = C.ishape, len(C.ishape)
    maps = C.weights
    if rank not in (2, 3) or maps.shape != (C.oshape[0], *shape):
        return None
    nz, (ny, nx) = shape[0] if rank == 3 else 1, shape[-2:]
    row = [f for f in before if isinstance(f, Mix)]
    masks = [f for f in before if not isinstance(f, Mix)]
    if len(row) > 1 or not all(isinstance(f, Multiply) for f in masks):
        return None
    if tuple(F.axes) != tuple(range(2 if row else 1, rank + 1)):
        return None
    times = torch.broadcast_to(torch.as_tensor(times), encoding.oshape[1:])
    if bool((times != times[..., :1]).any()):
        return None
    times = times[..., 0]
    if times.dim() == 2:
        if bool((times != times[:1]).any()):
            return None
        times = times[0]
    weights = torch.ones(1 if row else nz, ny, device=maps.device)
    for f in masks:
        w = as_given(f)
        if f.ishape != f.oshape or w.is_complex() or f.pairs:
            return None
        w = torch.broadcast_to(
            _once(w), (*f.oshape[:-1], w.shape[-1] if w.stride(-1) else 1)
        )
        if bool((w != w[:1]).any()) or bool((w != w[..., :1]).any()):
            return None
        weights = weights * w[0, ..., 0].reshape(weights.shape).to(weights)
    if row:
        w = row[0].weights
        if row[0].packed or row[0].places is not None or w.shape[0] != 1:
            return None
        w = w.expand(*w.shape[:2], *(ny, nx)[4 - w.dim() :]) if w.dim() < 4 else w
        if w.dim() != 4 or bool((w != w[..., :1]).any()):
            return None
        weights = weights * w[0, ..., 0]
    lines = (weights != 0).any(0).nonzero().flatten()
    if not len(lines):
        return None
    field = torch.broadcast_to(torch.as_tensor(field), shape)
    own = Lines(
        maps.reshape(-1, nz, ny, nx),
        field.to(maps.device, torch.float32).reshape(nz, ny, nx),
        times.to(maps.device, torch.float32)[lines],
        lines,
        weights[:, lines],
        bool(row),
    )
    return LineTimes(own, shape, encoding.oshape)


#: Bins of the field map, and of the time where there are more samples than this, that
#: the segments are fitted over; between two bins the factors run evenly.
BINS = 2048


def _between(table: torch.Tensor, low: float, high: float, at: torch.Tensor):
    """``table`` ``(segments, bins)`` over ``low .. high``, read at ``at``."""
    u = (at.to(torch.float64) - low) * ((table.shape[1] - 1) / (high - low))
    u = u.clamp_(0, table.shape[1] - 1)
    i = u.long().clamp_(max=table.shape[1] - 2)
    part = (u - i).to(torch.float32)
    table = table.to(torch.complex64)
    return torch.stack([torch.lerp(t[i], t[i + 1], part + 0j) for t in table])


def fitted(field, times, inside, tolerance: float):
    """``b`` ``(segments, *times)`` and ``c`` ``(segments, *field)`` whose products add
    up to ``exp(2 pi i field times)``: as few as stay within ``tolerance`` for every
    time and every field between the extremes of ``inside``.

    The best factors of a matrix are its singular vectors (mri-nufft's
    ``compute_svd_coefficients``); how many are needed is measured here, not taken from
    the product of bandwidth and time."""
    device, times = field.device, times.to(field.device)
    low, high = float(inside.min()), float(inside.max())
    bins = torch.linspace(low, high, BINS, dtype=torch.float64)
    known, where = times.to(torch.float64).unique(return_inverse=True)
    few = len(known) <= BINS
    t = known.cpu()
    if not few:
        t = torch.linspace(float(t[0]), float(t[-1]), BINS, dtype=torch.float64)
    angle = 2 * math.pi * t[:, None] * bins
    E = torch.polar(torch.ones_like(angle), angle)
    U = torch.linalg.svd(E[:, :: 2 if len(t) < BINS // 2 else 1], full_matrices=False)[
        0
    ]
    C, left, count = U.mH @ E, E, 0
    while count < U.shape[1] and float(left.abs().max()) > tolerance:
        # A few at a time would do as well; there are some ten in all.
        left = left - U[:, count, None] * C[count]
        count += 1
    count = max(1, count)
    b, c = U[:, :count].T.contiguous().to(device), C[:count].to(device)
    if few:
        b = b.to(torch.complex64)[:, where]
    else:
        b = _between(b, float(t[0]), float(t[-1]), times)
    return b, _between(c, low, high, field)
