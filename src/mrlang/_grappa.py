"""GRAPPA and slice GRAPPA as linear operators on Cartesian k-space.

Calibration is bartorch's (``grappa_kernel``, ``slice_grappa_kernel`` and
``lattice_cell`` in src/bartorch/tools/_grappa.py, the operators of
src/bartorch/linop/_grappa.py); src/tests/test_grappa.py compares them.

How it is applied is not.  On a regular lattice a source at a given offset
reaches one kind of missing sample only, so the kernels of all the kinds are
one convolution of the acquired samples, and a convolution of k-space is a
multiplication in the image.  Behind an inverse transform and a coil
combination nothing of it is left but the maps:

    Coils(maps).H @ FFT.H @ Grappa  =  Coils(other maps).H @ FFT.H @ mask

with ``other maps[c] = sum_j conj(w[j, c]) maps[j]`` (``combined``).  Slice
GRAPPA in front of it goes into the same maps, one set per slice, behind the
phase that shifted the slice.  ``_linop._simplified`` applies the rule, so the
product a user writes is one compiled kernel, forward, adjoint and normal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._autograd import no_gradient
from ._coils import CoilKernels, maps_of
from ._linop import FFT, Coils, LinearOperator, Mix, Multiply, Sampling, _Adjoint, bare
from ._ramp import _tensor

#: Bytes of gathered sources at a time, where the kernels run in k-space.
_GATHERED = 32 << 20


# Calibration ---------------------------------------------------------------


def lattice_cell(mask: torch.Tensor) -> torch.Tensor:
    """One period of a regular sampling pattern, from the first sample of every
    axis on (bartorch's ``lattice_cell``).  Lines left out at an end, as in
    partial Fourier, do not break the period; an axis sampled in full has one
    of length one."""
    mask = _tensor(mask).to("cpu") != 0
    if not mask.any():
        raise ValueError("the sampling pattern samples nothing")
    folded = mask
    for axis, p in enumerate([_period(mask, a) for a in range(mask.dim())]):
        n = folded.shape[axis]
        shape = list(folded.shape)
        shape[axis] = -n % p
        folded = torch.cat([folded, folded.new_zeros(shape)], axis)
        folded = folded.unflatten(axis, (-1, p)).any(axis)
    return folded


def _period(mask: torch.Tensor, axis: int) -> int:
    n = mask.shape[axis]
    lines = mask.movedim(axis, 0).reshape(n, -1).any(1).nonzero().flatten()
    first, last = int(lines[0]), int(lines[-1])
    for p in range(1, last - first + 1):
        width = last - first + 1 - p
        if torch.equal(
            mask.narrow(axis, first, width), mask.narrow(axis, first + p, width)
        ):
            return p
    return n


def _block(size: Sequence[int]) -> torch.Tensor:
    """The offsets ``(n, axes)`` of a block about its centre."""
    axes = [torch.arange(n, device="cpu") - n // 2 for n in size]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(size))


def _solved(normal: torch.Tensor, right: torch.Tensor, lam: float) -> torch.Tensor:
    """``W`` of ``W normal = right.mH`` by ridge regression, with ``lam`` relative to
    the mean energy of a source.  ``normal`` is changed."""
    diagonal = normal.diagonal()
    diagonal += lam * diagonal.real.mean()
    L, failed = torch.linalg.cholesky_ex(normal)
    if bool(failed):  # no ridge, and sources that depend on each other
        return torch.linalg.solve(normal, right).mH
    return torch.cholesky_solve(right, L).mH


def _energy(S: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``S @ S.mH``, added to ``out``.  Hermitian: of the products between groups of
    rows only one of each two is made, which is little more than half of them."""
    n = len(S)
    if out is None:
        out = S.new_zeros((n, n))
    step = max(64, -(-n // 8))
    for i in range(0, n, step):
        row = S[i : i + step] @ S[i:].mH
        out[i : i + step, i:] += row
        rest = row[:, step:]
        out[i + step :, i : i + step] += rest.mH
    return out


def _blocks_of(k: torch.Tensor, offsets: torch.Tensor, half: Sequence[int]):
    """What lies at ``offsets`` from every place whose whole block is inside
    ``k``, ``(coils, *grid)``: ``(coils * offsets, places)``."""
    grid = k.shape[1:]
    rows = [
        k[
            (
                slice(None),
                *(
                    slice(h + d, g - h + d)
                    for h, d, g in zip(half, o, grid, strict=True)
                ),
            )
        ]
        for o in offsets.tolist()
    ]
    return torch.stack(rows, 1).reshape(k.shape[0] * len(rows), -1)


def _checked_size(size, axes: int, grid) -> tuple[int, ...]:
    size = (size,) * axes if isinstance(size, int) else tuple(size)
    if len(size) != axes:
        raise ValueError(f"a kernel over {axes} axes has as many sizes, not {size}")
    if any(n % 2 == 0 for n in size):
        raise ValueError(f"a kernel is centred on its target: {size} must be odd")
    if any(n > g for n, g in zip(size, grid, strict=True)):
        raise ValueError(f"a {size} kernel does not fit the calibration {tuple(grid)}")
    return size


def _calibrated(acs, cell, size, lam: float) -> torch.Tensor:
    """The kernels of all the missing samples of ``cell`` as one convolution
    ``(coils, coils, *size)``: entry ``[j, c, *o]`` takes coil ``c`` at
    ``o - size // 2`` from the sample of coil ``j`` it helps to fill."""
    coils, period = acs.shape[0], torch.tensor(cell.shape, device="cpu")
    offsets, half = _block(size), [n // 2 for n in size]
    W = torch.zeros(coils, coils, len(offsets), dtype=acs.dtype, device=acs.device)
    centre = len(offsets) // 2
    targets = _blocks_of(acs, offsets[centre : centre + 1], half)
    seen = torch.zeros(len(offsets), dtype=torch.bool, device="cpu")
    for target in torch.nonzero(~cell):
        near = cell[tuple(((target + offsets) % period).T)]
        if bool(seen[near].any()):
            # The same shift of the lattice: the same kernel (one class per
            # coset), or no lattice at all.
            if bool(seen[near].all()):
                continue
            raise ValueError("the pattern is not a lattice: no one kernel fills it")
        if not bool(near.any()):
            raise ValueError(f"a {size} kernel reaches no sample of the lattice")
        seen |= near
        sources = _blocks_of(acs, offsets[near], half)
        w = _solved(_energy(sources), sources @ targets.mH, lam)
        W[:, :, near.to(W.device)] = w.reshape(coils, coils, -1)
    W[range(coils), range(coils), centre] = 1
    return W.reshape(coils, coils, *size)


def _is_lattice(cell: torch.Tensor) -> bool:
    """Whether the samples of a period are one coset of a group: every shift
    between two samples leaves the pattern as it is."""
    points = cell.nonzero()
    dims = tuple(range(cell.dim()))
    first = points[0]
    return all(
        torch.equal(torch.roll(cell, (p - first).tolist(), dims), cell) for p in points
    )


# In the image --------------------------------------------------------------


def _turns(n: int, size: int, like: torch.Tensor) -> torch.Tensor:
    """``(n, size)``: what a sample taken from ``o`` further on is multiplied
    by in a centred image of ``n``, conjugated."""
    turns = ((torch.arange(n, device="cpu") - n // 2)[:, None] * _block((size,)).T) % n
    angle = 2 * math.pi * turns.double() / n
    return torch.polar(torch.ones_like(angle), angle).to(like.dtype).to(like.device)


def combined(maps: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """``sum_j conj(w[b, j, c]) maps[j, b]``, the maps ``(coils, items,
    *grid)`` that stand for a combination with ``maps`` after the convolution
    ``W``, ``(items, coils, coils, *size)``.  A kernel is expanded an axis at a
    time and only the last one makes a volume, as in ``_coils``."""
    grid = maps.shape[2:]
    items, coils = W.shape[0], W.shape[2]
    turns = [_turns(n, s, maps) for n, s in zip(grid, W.shape[3:], strict=True)]
    out = maps.new_zeros((coils, items, *grid))
    for c in range(coils):
        for b in range(items):
            for j in range(W.shape[1]):
                w = W[b, j, c].conj()
                for turn in turns:  # the axis in front goes, its long one comes last
                    w = torch.tensordot(w, turn, ([0], [1]))
                out[c, b].addcmul_(w.reshape(grid), maps[j, b])
    return out


def _combined_kernels(C: CoilKernels, W: torch.Tensor) -> CoilKernels | None:
    """The same for maps held as k-space kernels, as kernels: a product of two
    images is a convolution of their spectra, exact here."""
    fine = C.oversampling
    if fine != int(fine):
        return None
    step, d = int(fine), W.dim() - 3
    W = W[0].conj()
    if step > 1:
        wide = W.new_zeros(*W.shape[:2], *((n - 1) * step + 1 for n in W.shape[2:]))
        wide[(..., *(slice(None, None, step),) * d)] = W
        W = wide
    K = C.kernels.to(W.device)
    size = [m + w - 1 for m, w in zip(K.shape[1:], W.shape[2:], strict=True)]
    axes = tuple(range(-d, 0))
    a, b = torch.fft.fftn(K, size, axes), torch.fft.fftn(W, size, axes)
    made = torch.fft.ifftn((a[:, None] * b).sum(0), size, axes)
    return CoilKernels(
        made.to(C.kernels.device), C.ishape, oversampling=fine, scale=C.scale
    )


# In k-space ----------------------------------------------------------------


class _Gather:
    """Targets on a product of index vectors, each the weighted sum of the
    sources at ``offsets`` from it: ``out[:, b, t] = W[b] src[..., t + o]``."""

    def __init__(self, places, offsets, W) -> None:
        self.places, self.offsets, self.W = places, offsets, W

    def parts(self, grid, reach):
        """Indices of targets in the grid and of sources in the padded one, a
        bounded number at a time."""
        device = self.W.device
        wide = [n + 2 * r for n, r in zip(grid, reach, strict=True)]
        inner = torch.zeros((), dtype=torch.int64, device="cpu")
        outer = inner
        for a, where in enumerate(self.places):
            lift = where.reshape(-1, *(1,) * (len(grid) - 1 - a))
            inner = inner + lift * math.prod(grid[a + 1 :])
            outer = outer + (lift + reach[a]) * math.prod(wide[a + 1 :])
        strides = [math.prod(wide[a + 1 :]) for a in range(len(wide))]
        strides = torch.tensor(strides, device="cpu")
        shift = (self.offsets * strides).sum(-1)
        inner, outer = inner.reshape(-1), outer.reshape(-1)
        count = max(1, _GATHERED // (8 * self.W.shape[-1]))
        for i in range(0, len(inner), count):
            sources = outer[i : i + count] + shift[:, None]
            yield inner[i : i + count].to(device), sources.reshape(-1).to(device)


def _padded(k: torch.Tensor, reach, wrap: bool) -> torch.Tensor:
    """``k`` with ``reach`` more samples at both ends of its last axes: those
    of the other end, or zeros."""
    for a, r in enumerate(reach):
        axis = k.dim() - len(reach) + a
        n = k.shape[axis]
        if r and wrap:
            around = torch.arange(-r, n + r, device=k.device) % n
            k = k.index_select(axis, around)
        elif r:
            shape = list(k.shape)
            shape[axis] = n + 2 * r
            out = k.new_zeros(shape)
            out.narrow(axis, r, n).copy_(k)
            k = out
    return k


def _unpadded(k: torch.Tensor, reach, wrap: bool) -> torch.Tensor:
    """The adjoint of :func:`_padded`."""
    for a, r in enumerate(reach):
        axis = k.dim() - len(reach) + a
        n = k.shape[axis] - 2 * r
        if r and wrap:
            around = torch.arange(-r, n + r, device=k.device) % n
            shape = list(k.shape)
            shape[axis] = n
            k = k.new_zeros(shape).index_add_(axis, around, k)
        elif r:
            k = k.narrow(axis, r, n)
    return k


class _KernelsInKspace(LinearOperator):
    """What GRAPPA and slice GRAPPA share: kernels ``(items, coils, coils,
    *size)`` on a sampled lattice, and the two ways of applying them."""

    _native = True
    adjoint = False
    #: Where a source would lie past the edge of k-space.
    edges = "wrap"
    #: Whether they take slices apart that were excited together.
    slices_apart = False

    def _set_up(self, W, sampled, cell, edges) -> None:
        if edges not in ("wrap", "zero"):
            raise ValueError(f"edges are 'wrap' or 'zero', not {edges!r}")
        self.kernels, self.sampled, self.edges = W, sampled, edges
        self._cell = cell
        self._gathers: dict = {}

    @property
    def _label(self) -> str:
        why = "" if self.edges == "wrap" else ", which edges='zero' asks for"
        return f"kernels in k-space{why}"

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _mask(self, shape) -> LinearOperator:
        """The lattice, as the adjoint of an encoding has it."""
        on = self.sampled.to(self.kernels.device).float()
        return _Adjoint(Sampling(on, shape))

    def _on_lattice(self, mask) -> bool:
        """Whether ``mask`` is the lattice, which then changes nothing behind
        slices that were taken apart on it."""
        if not (self.slices_apart and isinstance(mask, Sampling)):
            return False
        shape = self.ishape if self.adjoint else self.oshape
        on = self.sampled.to(mask.weights.device)
        return bool((mask.weights.expand(shape)[0, 0] == on).all())

    def _reach(self) -> list[int]:
        return [n // 2 for n in self.kernels.shape[3:]]

    def _targets(self) -> list:
        raise NotImplementedError

    def _here(self, device):
        if device not in self._gathers:
            self._gathers[device] = [
                _Gather(g.places, g.offsets, g.W.to(device)) for g in self._targets()
            ]
        return self._gathers[device]

    def _filled(self, k: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Adds to ``out``, ``(items, coils, *grid)``, what the kernels make of
        ``k``, ``(items or 1, coils, *grid)``."""
        grid, reach = k.shape[2:], self._reach()
        src = _padded(k, reach, self.edges == "wrap").flatten(2)
        flat = out.flatten(2)
        for g in self._here(k.device):
            W = g.W.to(k.dtype)
            for at, sources in g.parts(grid, reach):
                rows = src.index_select(2, sources)
                rows = rows.reshape(k.shape[0], W.shape[-1], len(at))
                flat[:, :, at] += W @ rows
        return out

    def _spread(self, y: torch.Tensor, items: int) -> torch.Tensor:
        """The adjoint of :func:`_filled`."""
        grid, reach = y.shape[2:], self._reach()
        coils = self.kernels.shape[2]
        wide = [n + 2 * r for n, r in zip(grid, reach, strict=True)]
        acc = y.new_zeros((items, coils, math.prod(wide)))
        flat = y.flatten(2)
        for g in self._here(y.device):
            W = g.W.to(y.dtype).mH
            for at, sources in g.parts(grid, reach):
                rows = W @ flat[:, :, at]
                if items < rows.shape[0]:
                    rows = rows.sum(0, keepdim=True)
                acc.index_add_(2, sources, rows.reshape(items, coils, -1))
        return _unpadded(acc.reshape(items, coils, *wide), reach, self.edges == "wrap")


class Grappa(_KernelsInKspace):
    """GRAPPA: fills the samples a regular Cartesian scan leaves out.

        G = mr.Grappa(acs, mask, kernel_size=(3, 9, 9))
        filled = G(kspace)                      # k-space of every coil
        A = mr.Coils(maps, shape).H @ mr.FFT(G.oshape, axes=(1, 2, 3)).H @ G
        image = A(kspace)                       # one kernel, no filled k-space
        B = A @ mr.Sampled(lines, G.ishape, ndim=3).H   # (n, 2) places in z, y
        image = B(acquired)                     # the same from (coils, n, x)

    ``acs`` is fully sampled k-space ``(coils, *region)`` and ``mask`` the
    pattern on the grid, ``(*grid)``: a lattice, every ``R``-th line and any
    shift from one line to the next (CAIPI), along one axis or several.  It is
    read off the mask, whose lines missing at an end (partial Fourier) stay
    missing but for what the kernels reach; samples off the lattice, such as
    calibration lines inside the scan, are not used.  With ``(items, coils,
    *region)`` every item (the slices of a multiband group) has kernels of its
    own, and k-space is ``(coils, items, *grid)``.

    ``kernel_size`` is odd along every axis; ``None`` in a tuple stands for
    one where the axis is sampled in full and for the smallest size past a
    period elsewhere.  ``lambda_`` is relative to the mean energy of a source.

    The kernels are fixed once made, so a series is filled with those of its
    first frame.  In front of the transform and the coil combination they
    become part of the coil maps: the product costs what the adjoint of
    ``mr.Sense`` does, whatever the size of the kernels.  Alone, or in front of
    anything else, they are applied in k-space, which is much slower.

    ``edges``: at the outermost samples part of a kernel lies past the edge of
    k-space.  ``"wrap"`` takes the samples of the other end there, as k-space
    of an image made by an FFT does; it is also the more accurate of the two.
    ``"zero"`` takes zeros, as bartorch does, and always runs in k-space.
    """

    def __init__(
        self,
        calibration: torch.Tensor,
        mask: torch.Tensor,
        kernel_size: int | Sequence[int | None] = 5,
        lambda_: float = 1e-3,
        edges: str = "wrap",
    ) -> None:
        no_gradient("GRAPPA", calibration=calibration)
        mask = _tensor(mask).detach().to("cpu") != 0
        extra = calibration.dim() - mask.dim() - 1
        if extra not in (0, 1):
            raise ValueError(
                f"calibration {tuple(calibration.shape)} is not ([items,] coils, "
                f"*region) for a grid of {tuple(mask.shape)}"
            )
        acs = calibration.to(torch.complex64)
        acs = acs if extra else acs[None]
        cell = lattice_cell(mask)
        if not _is_lattice(cell):
            raise ValueError("the sampling pattern is not a regular lattice")
        if not isinstance(kernel_size, int):
            kernel_size = tuple(
                (1 if p == 1 else p + 1 + p % 2) if n is None else n
                for n, p in zip(kernel_size, cell.shape, strict=True)
            )
        size = _checked_size(kernel_size, mask.dim(), acs.shape[2:])
        W = torch.stack([_calibrated(item, cell, size, lambda_) for item in acs])
        grid = tuple(mask.shape)
        repeat = [-(-n // p) for n, p in zip(grid, cell.shape, strict=True)]
        lattice = cell.repeat(repeat)[tuple(slice(n) for n in grid)]
        items = (acs.shape[0],) if extra else ()
        self.ishape = self.oshape = (acs.shape[1], *items, *grid)
        self._set_up(W, lattice, cell, edges)

    def matches(self, mask: torch.Tensor) -> bool:
        """Whether the kernels serve data sampled under ``mask``."""
        mask = _tensor(mask)
        return tuple(mask.shape) == tuple(self.sampled.shape) and torch.equal(
            self._cell, lattice_cell(mask)
        )

    def _targets(self) -> list:
        grid, cell, W = self.sampled.shape, self._cell, self.kernels.flatten(3)
        offsets, period = _block(self.kernels.shape[3:]), torch.tensor(
            cell.shape, device="cpu"
        )
        reach = self._reach()
        everywhere = [torch.arange(n, device="cpu") for n in grid]
        out = []
        # Where the lattice does not close on itself, a kernel past the edge
        # finds samples at offsets of any kind: all of them count there.
        seams = [
            (
                (w < r) | (w >= n - r)
                if self.edges == "wrap" and n % p
                else torch.zeros(n, dtype=torch.bool, device="cpu")
            )
            for w, r, n, p in zip(everywhere, reach, grid, cell.shape, strict=True)
        ]
        for a, seam in enumerate(seams):
            places = [
                w[~s] if b < a else w[s] if b == a else w
                for b, (w, s) in enumerate(zip(everywhere, seams, strict=True))
            ]
            if bool(seam.any()):
                used = W.abs().amax((0, 1, 2)).cpu() > 0
                out.append(_Gather(places, offsets[used], self._rows(W, used)))
        for target in torch.nonzero(~cell):
            near = cell[tuple(((target + offsets) % period).T)]
            places = [
                w[(w % p == t) & ~s]
                for w, p, t, s in zip(
                    everywhere, cell.shape, target.tolist(), seams, strict=True
                )
            ]
            out.append(_Gather(places, offsets[near], self._rows(W, near)))
        plain = self.sampled.clone()
        for a, seam in enumerate(seams):
            lift = seam.reshape(-1, *(1,) * (len(grid) - 1 - a))
            plain &= ~lift
        self._gathers["plain"] = plain  # the adjoint has this table too
        return out

    @staticmethod
    def _rows(W, used) -> torch.Tensor:
        """``(items, coils, coils * offsets)``."""
        return W[..., used.to(W.device)].flatten(2)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        items = len(self.ishape) > 1 + self.sampled.dim()
        k = x.transpose(0, 1) if items else x[None]
        self._here(x.device)  # makes the samples that stay
        on = self.sampled.to(x.device)
        plain = k * self._gathers["plain"].to(x.device)  # acquired samples as they are
        if self.adjoint:
            out = self._spread(k, k.shape[0]) * on + plain
        else:
            out = self._filled(k * on, plain)
        out = out.transpose(0, 1) if items else out[0]
        return out.contiguous()

    def _merged(self, C: Multiply, F: FFT) -> list[LinearOperator] | None:
        """``[C'.H, F.H, mask]`` for ``C.H @ F.H @ self``."""
        made = _with_kernels(self, C, self.kernels)
        return made and [bare(made.H), bare(F.H), self._mask(self.ishape)]


class SliceGrappa(_KernelsInKspace):
    """Split-slice GRAPPA: separates the slices of a multiband acquisition.

        S = mr.SliceGrappa(references, slice_phase, mask, kernel_size=(9, 9))
        G = mr.Grappa(acs, mask, kernel_size=(9, 9))        # acs of every slice
        A = mr.Coils(maps, image).H @ mr.FFT(G.oshape, axes=(2, 3)).H @ G @ S
        images = A(kspace)                                  # one kernel
        B = A @ mr.Sampled(lines, S.ishape, ndim=2).H       # (n, 1) lines
        images = B(acquired)                                # from (coils, n, x)

    ``references`` ``(slices, coils, *grid)`` are the slices scanned one at a
    time on the lines of the multiband scan (zero or anything elsewhere),
    ``slice_phase`` ``(slices, lines)`` the phase each has on every line (as in
    ``mr.Sense``: the CAIPI shifts), with any magnitude, and ``mask``
    ``(*grid)`` the lines acquired, evenly spaced along the first axis.  From
    ``(coils, *grid)`` to ``(coils, slices, *grid)``, on the acquired lines,
    each slice without its phase.  ``kernel_size`` counts acquired lines along
    the first axis.  Every other slice's signal is a target of zero, the
    split-slice calibration that keeps slices from leaking into each other.

    ``edges`` and what becomes of the kernels in front of a transform and a
    coil combination are as for :class:`Grappa`.  The phase has to advance by
    the same angle from line to line for the latter.
    """

    slices_apart = True

    def __init__(
        self,
        references: torch.Tensor,
        slice_phase: torch.Tensor,
        mask: torch.Tensor,
        kernel_size: int | Sequence[int] = (3, 5),
        lambda_: float = 1e-3,
        edges: str = "wrap",
    ) -> None:
        no_gradient(
            "Slice GRAPPA",
            references=references,
            slice_phase=_tensor(slice_phase),
        )
        mask = _tensor(mask).detach().to("cpu") != 0
        grid = tuple(references.shape[2:])
        lines = mask.reshape(mask.shape[0], -1).any(1).nonzero().flatten()
        steps = torch.unique(lines[1:] - lines[:-1])
        if len(steps) != 1 or mask.shape[0] != grid[0]:
            raise ValueError("the lines of a multiband scan are evenly spaced")
        self.step, first = int(steps[0]), int(lines[0]) % int(steps[0])
        refs = references.to(torch.complex64)[:, :, lines.to(references.device)]
        phase = _tensor(slice_phase).to(refs.device, torch.complex64)
        if tuple(phase.shape) != (refs.shape[0], grid[0]):
            raise ValueError(
                f"a phase is (slices, lines), {(refs.shape[0], grid[0])}, "
                f"not {tuple(phase.shape)}"
            )
        size = _checked_size(kernel_size, len(grid), refs.shape[2:])
        slices, coils, d = refs.shape[0], refs.shape[1], len(grid)
        on_lines = phase[:, lines.to(phase.device)]
        encoded = refs * on_lines.reshape(slices, 1, -1, *(1,) * (d - 1))
        offsets, half = _block(size), [n // 2 for n in size]
        centre = len(offsets) // 2
        # One system for all the slices: the sources are the same.
        normal, right = None, []
        for e in encoded:
            sources = _blocks_of(e, offsets, half)
            normal = _energy(sources, normal)
            right.append(sources @ sources[centre :: len(offsets)].mH)
        U = _solved(normal, torch.cat(right, 1), lambda_)
        U = U.reshape(slices, coils, coils, *size)
        # Taken in front of the kernels, the phase of a slice changes them by
        # what it advances from the target to the source.
        advance = on_lines[:, 1:] * on_lines[:, :-1].conj()
        turn = advance.sum(1)
        turn = turn / turn.abs()
        size0 = on_lines.abs()
        self._regular = bool(
            ((advance / advance.abs() - turn[:, None]).abs() < 1e-3).all()
            and (size0 - size0[:, :1]).abs().max() < 1e-3 * size0.max()
        )
        self._raw, self._turn = U, turn
        self.phase = phase
        W = U.new_zeros(slices, coils, coils, (size[0] - 1) * self.step + 1, *size[1:])
        rows0 = torch.arange(size[0], device="cpu") - size[0] // 2
        angle = torch.angle(turn)[:, None] * rows0.to(turn.device)
        along = torch.polar(torch.ones_like(angle), angle)
        W[:, :, :, :: self.step] = U * along.reshape(slices, 1, 1, -1, *(1,) * (d - 1))
        on = torch.zeros(grid[0], *(1,) * (d - 1), dtype=torch.bool, device="cpu")
        on[first :: self.step] = True
        self.ishape, self.oshape = (coils, *grid), (coils, slices, *grid)
        self._set_up(W, on.expand(grid), None, edges)
        if not self._regular:
            raise ValueError(
                "the phase of a slice has to advance evenly from line to line"
            )

    def _row(self) -> torch.Tensor:
        """``1 / phase`` on the acquired lines, conjugated: the matrix that
        adds the slices up, whose adjoint takes the phases off."""
        grid = self.sampled.shape
        phase = self.phase.reshape(*self.phase.shape, *(1,) * (len(grid) - 1))
        on = self.sampled.to(phase.device)
        energy = phase.abs().square()
        safe = torch.where(energy > 0, energy, torch.ones_like(energy))
        return (phase / safe * on).expand(-1, *grid)

    def _targets(self) -> list:
        grid, size = self.sampled.shape, self.kernels.shape[3:]
        offsets, W = _block(size), self.kernels.flatten(3)
        used = offsets[:, 0] % self.step == 0
        if self.edges == "wrap" and grid[0] % self.step:
            used[:] = True
        places = [torch.arange(n, device="cpu") for n in grid]
        if self.edges == "zero" or grid[0] % self.step == 0:
            places[0] = self.sampled.reshape(grid[0], -1)[:, 0].nonzero().flatten()
        return [_Gather(places, offsets[used], W[..., used.to(W.device)].flatten(2))]

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        row = self._row().to(x.device)[:, None]
        if not self.adjoint:
            slices = x[None] * row.conj()
            made = self._filled(slices, torch.zeros_like(slices).contiguous())
            return made.transpose(0, 1).contiguous()
        back = self._spread(x.transpose(0, 1), row.shape[0])
        return (back * row).sum(0)

    def _merged(self, C: Multiply, F: FFT) -> list[LinearOperator] | None:
        from ._shape import Reshape

        made = _with_kernels(self, C, self.kernels)
        if made is None:
            return None
        coils, *grid = self.ishape
        add = Mix(self._row()[None].contiguous(), self.oshape, axis=1)
        drop = Reshape(self.ishape, add.oshape)
        return [bare(made.H), bare(F.H), bare(add.H), bare(drop.H)]


def _with_kernels(G, C: Multiply, W: torch.Tensor) -> Coils | None:
    """The maps of ``C`` with the kernels of ``G`` in them, kept on ``C`` for
    the next product of the two."""
    if G.edges != "wrap":
        return None
    kept = C.__dict__.setdefault("_with_kernels", {})
    if id(G.kernels) in kept and kept[id(G.kernels)][0] is G.kernels:
        return kept[id(G.kernels)][1]
    items = W.shape[0]
    if isinstance(C, CoilKernels):
        made = None if items > 1 or C.ishape != C.spatial else _combined_kernels(C, W)
    else:
        maps = maps_of(C).reshape(C.oshape).to(torch.complex64)
        batch = len(C.oshape) - 1 > W.dim() - 3
        made = combined(maps if batch else maps[:, None], W.to(maps.device))
        # Combining maps creates new values. The stored precision of the
        # original maps does not permit rounding this product a second time.
        storage = torch.complex64 if C._asked else None
        made = Coils(made.reshape(C.oshape), C.ishape, storage=storage)
    if made is not None:
        kept[id(G.kernels)] = (G.kernels, made)
    return made
