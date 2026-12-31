"""Ready-made programs written with mrlang's operators and solvers alone.

    from mrlang import tools

    fit = tools.nlinv(y, (256, 256), traj)
    A = mr.Sense(fit.coils(), traj=traj)

    phase = tools.partial_fourier_phase(image, mask)
    whole = tools.homodyne(image, mask)

Nothing in mrlang imports this module.

``nlinv`` finds coil maps and an image from the same data, as BART's does.
Image and coils are both unknown, the coils as a small block of k-space each
(``SmoothMaps``), which is what is returned: maps are made from it only where
an operator needs them, a coil at a time (``CoilKernels``).  By default the
fit sees the centre of k-space alone, on a grid of its size, as bartorch's
``nlinv_maps`` has it (src/bartorch/apps/_calibration.py); the blocks then
stand for maps of any size.

``coarse_to_fine`` fits the parameter maps of a volume and its coils with the
first steps on a smaller grid, at a fraction of the time.

``igrog`` moves non-Cartesian samples to the nearest grid points, so that the
scan can be solved as a Cartesian one: faster, approximate, and only where the
caller asks for it.

``partial_fourier_phase`` and ``homodyne`` are for scans that left out one end
of k-space (bartorch's src/bartorch/_partial_fourier.py, BART's src/homodyne.c).

``smooth_where`` finds the edges of an anatomical image, across which another one is not
to be smoothed.  ``reweighted`` runs any solve again with less weight for the samples
that did not fit.

``PERK`` learns T1, T2 and other parameters from simulated signals, and finds them in
images by one fixed sum a voxel.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import math
from collections.abc import Sequence

import torch

from ._algebra import Identity
from ._autograd import recorded
from ._coarse import coarse_to_fine
from ._coils import CoilKernels, _resize_centre, kernels_to_maps
from ._encodings import DynamicNUFFT
from ._igrog import Gridded, calibration, igrog
from ._joint import JointCoils, SmoothMaps
from ._linop import FFT, Diagonal, LinearOperator, Mix, RealPart, Sampling
from ._model import irgnm
from ._nlop import NonlinearOperator
from ._partial_fourier import RealImage
from ._perk import PERK, Estimate
from ._robust import Reweighted, reweighted, smooth_where
from ._shape import Reshape

__all__ = [
    "PERK",
    "CoilFit",
    "Estimate",
    "Gridded",
    "Reweighted",
    "calibration",
    "coarse_to_fine",
    "homodyne",
    "igrog",
    "nlinv",
    "partial_fourier_phase",
    "partial_fourier_range",
    "reweighted",
    "smooth_where",
]


class _Image(NonlinearOperator):
    """One image as the model of its own: ``(1, *spatial)`` both ways."""

    def __init__(self, spatial: Sequence[int], real: bool, framed: bool) -> None:
        self.ishape = self.oshape = (1, *spatial)
        self.real, self.framed = int(real), framed

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return x.real + 0j if self.real else x

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        if self.real:
            return RealPart(self.ishape, self.real)
        return Identity(self.ishape)

    def _framed_linearization(self, x):
        # The only stored coefficient is one, exactly representable even
        # in BF16. Keep the fused pass without rounding image values.
        return self._approximate(x, None)

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        if not self.framed:
            return self._evaluate_and_linearize(x)
        # As a series of one image, whose step is a pass in C++ (_joint).
        one = torch.ones((1, *self.ishape), dtype=torch.bfloat16, device=x.device)
        J = Mix(one, self.ishape) @ RealPart(self.ishape, self.real)
        return self._evaluate(x), J


@dataclasses.dataclass(frozen=True)
class CoilFit:
    """What :func:`nlinv` found."""

    #: The image on the grid of the fit, times the coils' root sum of squares.
    image: torch.Tensor
    #: The coils, ``(coils, *block)``, for maps over ``spatial``.
    kernels: torch.Tensor
    #: How many times wider than the image the grid is that they lie on.
    oversampling: float
    #: The image the maps are for.
    spatial: tuple[int, ...]
    #: Whether the first axis of the image, and the kernels' second, is of slices
    #: excited together.
    slices: bool = False

    def of_slice(self, s: int) -> CoilFit:
        """One of the slices as a fit of its own."""
        image, kernels = self.image[s : s + 1].flatten(0, 1), self.kernels[:, s]
        return CoilFit(image, kernels, self.oversampling, self.spatial[1:])

    def _each(self) -> list[CoilFit]:
        return [self.of_slice(s) for s in range(self.spatial[0])]

    def rss(self) -> torch.Tensor:
        """The maps' root sum of squares, made a coil at a time."""
        if self.slices:
            return torch.stack([one.rss() for one in self._each()])
        if recorded(self.kernels):  # nothing is written twice
            maps = kernels_to_maps(
                self.kernels, self.spatial, oversampling=self.oversampling
            )
            return torch.view_as_real(maps).square().sum((0, -1)).sqrt()
        out = torch.zeros(self.spatial, device=self.kernels.device)
        into = torch.empty(self.spatial, dtype=self.kernels.dtype, device=out.device)
        for k in self.kernels:
            kernels_to_maps(k, self.spatial, into, oversampling=self.oversampling)
            out.addcmul_(into.real, into.real).addcmul_(into.imag, into.imag)
        return out.sqrt_()

    def coils(
        self, image_shape: Sequence[int] | None = None, normalized: bool = True
    ) -> CoilKernels:
        """The maps as an operator that keeps the kernels, for ``Sense``;
        ``normalized`` to a root sum of squares of one, by one real image.
        Slices excited together have theirs in :meth:`maps`."""
        if self.slices:
            raise ValueError(
                "coils() is of one slice, fit.of_slice(s): several are "
                "mr.Sense(fit.maps(), sets=True, ...)"
            )
        scale = self.rss().clamp(min=1e-12).reciprocal_() if normalized else None
        shape = self.spatial if image_shape is None else tuple(image_shape)
        return CoilKernels(self.kernels, shape, self.oversampling, scale)

    def maps(self, normalized: bool = True) -> torch.Tensor:
        """All of them written out, ``(coils, *spatial)``; of slices excited
        together ``(slices, coils, y, x)``, as ``Sense(sets=True)`` takes them."""
        if self.slices:
            return torch.stack([one.maps(normalized) for one in self._each()])
        scale = self.rss().clamp(min=1e-12).reciprocal_() if normalized else None
        return kernels_to_maps(
            self.kernels, self.spatial, oversampling=self.oversampling, scale=scale
        )


def nlinv(
    y: torch.Tensor,
    spatial: Sequence[int],
    traj: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
    slice_phase: torch.Tensor | None = None,
    size: int | None = 24,
    radius: float | None = 12.0,
    real: bool = False,
    a: float = 220.0,
    b: float = 32.0,
    oversampling: float | None = None,
    iters: int = 8,
    alpha: float = 1.0,
    alpha_min: float = 0.0,
    redu: float = 2.0,
    cg_iters: int = 100,
    cg_tol: float = 0.1,
) -> CoilFit:
    """An image and the coils' maps from k-space alone, by regularized
    nonlinear inversion (BART ``src/noir``, ``nlinv -m1``).

    ``y`` is ``(coils, *spatial)`` on the grid, zero (or outside ``mask``)
    where nothing was measured, or ``(coils, *samples)`` along ``traj``,
    ``(*samples, ndim)`` in grid units as :class:`NUFFT` takes it.

    ``slice_phase``, ``(slices, ...)``: for ``spatial = (slices, ny, nx)``, slices
    excited together, whose images and coils are found at once from their sums,
    each under its phases (BART's ``nlinv`` of data with a slice axis).  Those
    broadcast over the leading axes of the samples along ``traj`` (one a spoke), or
    over the grid, ``(slices, ny, nx)`` or ``(slices, partitions, 1, 1)`` for ``y``
    and ``mask`` with the partitions in front of the grid, ``(coils, partitions, ny,
    nx)``.

    The fit takes the ``size`` middle lines of every axis, or the samples
    within ``radius`` of the centre, on a grid as small; ``None`` takes all of
    k-space on the grid of ``spatial``.  The coils are as smooth either way:
    ``a`` is that of the whole grid.  They lie on a grid ``oversampling`` times
    as wide, 2 along a trajectory and 1 on the grid as in BART.

    The rest are BART's settings; 3-D maps go on improving past its 8 steps
    (simulated radial data: 16 % off after 8, 3.6 % after 12, 0.7 % after 16).
    Returns a :class:`CoilFit`; its ``coils()``
    goes to ``Sense`` in place of maps.
    """
    spatial, coils = tuple(spatial), y.shape[0]
    y, slices = y.to(torch.complex64), 1
    if slice_phase is not None:
        slices, *spatial = spatial
        spatial, phase = tuple(spatial), torch.as_tensor(slice_phase).to(y.device)
        phase = phase.to(torch.complex64)
        if len(spatial) != 2 or phase.shape[0] != slices:
            raise ValueError(
                "slices excited together are spatial = (slices, ny, nx) and "
                f"slice_phase (slices, ...), not {(slices, *spatial)} and "
                f"{tuple(phase.shape)}"
            )
        if traj is None and y.dim() == 3:  # one partition
            y, phase = y[:, None], phase.reshape(slices, 1, *phase.shape[1:])
            mask = mask if mask is None else mask[None]
    wanted = spatial if traj is None else tuple(traj.shape[:-1])
    ahead = () if traj is not None or slice_phase is None else tuple(y.shape[1:-2])
    if tuple(y.shape[1:]) != (*ahead, *wanted):
        raise ValueError(
            f"k-space of one image is (coils, {', '.join(map(str, wanted))}), not "
            f"{tuple(y.shape)}: call nlinv for each slice or frame"
        )
    if traj is None:
        grid = tuple(n if size is None else min(size, n) for n in spatial)
        if mask is None:
            mask = (y != 0).any(0)
        mask = mask.expand(*ahead, *spatial).to(torch.float32)
        if ahead:
            phase = phase.reshape(*phase.shape, *(1,) * (4 - phase.dim()))
            phase = phase.expand(slices, *ahead, *spatial)
        for axis, n in enumerate(grid):
            at = axis + len(ahead)
            y = _resize_centre(y, at + 1, n)
            mask = _resize_centre(mask, at, n)
            if ahead:
                phase = _resize_centre(phase, at + 1, n)
        y, mask = y * mask, mask.contiguous()
        y = y if ahead else y[:, None]
    else:
        grid = spatial
        if slice_phase is not None:
            along = tuple(phase.shape[1:])
            if along != wanted[: len(along)]:
                raise ValueError(
                    f"slice_phase {tuple(phase.shape)} does not go along the "
                    f"leading axes of the samples {wanted}"
                )
            phase = phase.reshape(*phase.shape, *(1,) * (len(wanted) - len(along)))
            phase = phase.expand(slices, *wanted)
        if radius is not None:
            grid = tuple(min(2 * math.ceil(radius), n) for n in spatial)
            near = traj.square().sum(-1) <= radius**2
            y, traj = y[:, near], traj[near]
            phase = None if slice_phase is None else phase[:, near]
        y = y.reshape(coils, 1, -1).contiguous()
        traj = traj.reshape(-1, len(grid)).contiguous()
    # As smooth as on the whole grid.  (bartorch's _scaled_sobolev takes the
    # widest axis for all, as BART has one number; this is exact for each.)
    smooth = [a * (m / n) ** 2 for n, m in zip(spatial, grid, strict=True)]
    if oversampling is None:
        oversampling = 1.0 if traj is None else 2.0
    together = slice_phase is not None
    whole = (slices, *grid) if together else grid
    W = SmoothMaps(
        *(coils, whole, [None, *smooth] if together else smooth),
        *(b, oversampling, y.device),
    )
    G = JointCoils(_Image(whole, real, traj is not None), coils, W)
    if traj is None:
        F = FFT(G.oshape, axes=range(len(G.oshape) - len(grid), len(G.oshape)))
        if together:  # the image's own axis has length one
            onto = (coils, slices, *grid)
            # The samples left out have no phase, and no factor of their own.
            row = (phase * mask).movedim(0, 1).contiguous()
            F = FFT(onto, axes=(2, 3)) @ Reshape(onto, G.oshape)
            E: LinearOperator = Mix(row, onto, axis=1) @ F
        else:
            E = Sampling(mask, G.oshape) @ F
        size_of_data = float(torch.view_as_real(y.detach()).square().sum().sqrt())
    else:
        # The last steps look for what is left of the data once the image is
        # taken off, with little to hold them: a transform good to 1e-3 left the
        # image 2 % off on a CPU and 20 % on a card.  This one is no slower.
        fine = dict(tolerance=1e-5, upsampling=2.0)
        if together:
            fine["slice_phase"] = phase.reshape(slices, -1)
        E = DynamicNUFFT(traj[None], G.oshape, **fine)
        # Off the grid BART's data are the gridded images.
        size_of_data = float(torch.view_as_real(E.H(y.detach())).square().sum().sqrt())
    size_of_data /= math.sqrt(slices)  # as much for each, as BART has it
    if size_of_data == 0:
        raise ValueError("no data at the centre of k-space")
    x = irgnm(
        *(E @ G, 100.0 / size_of_data * y, G.initial(1.0, device=y.device)),
        **dict(iters=iters, alpha=alpha, alpha_min=alpha_min, redu=redu),
        **dict(cg_iters=cg_iters, cg_tol=cg_tol),
    )
    # From the unitary transform of the small grid to that of the large one.
    grown = math.sqrt(math.prod(spatial) / math.prod(grid))
    found = CoilFit(x[:0], G.kernels(x), oversampling, whole, together)
    image = G.model(x[:1])[0] * found.rss() * (size_of_data / 100.0)
    spatial = (slices, *spatial) if together else spatial
    return CoilFit(image, grown * found.kernels, oversampling, spatial, together)


def partial_fourier_range(mask: torch.Tensor, axis: int) -> tuple[int, int] | None:
    """First and last acquired line along ``axis`` of a sampling mask, or None
    where neither end is left out: where the lines missing there are no more
    than the widest gap between acquired ones.  Index 0 of an even axis, which
    has no mirror image, does not count.  (bartorch's function of that name.)
    """
    axis = axis % mask.dim()
    lines = (mask != 0).movedim(axis, 0).flatten(1).any(1).nonzero().flatten()
    if len(lines) < 2:
        return None
    n, gap = mask.shape[axis], int(lines.diff().max()) - 1
    first, last = int(lines[0]), int(lines[-1])
    low, high = first, n - 1 - last
    if max(low, high) - int(n % 2 == 0 and low == high + 1) <= gap:
        return None
    return first, last


def _left_out(image: torch.Tensor, mask: torch.Tensor):
    """The axes of ``image``, from the last, with an end left out, and the range
    acquired along each."""
    if tuple(mask.shape) != tuple(image.shape[-mask.dim() :]):
        raise ValueError(
            f"a mask over {tuple(mask.shape)} for an image of {tuple(image.shape)}"
        )
    found = ((a, partial_fourier_range(mask, a)) for a in range(-mask.dim(), 0))
    return [(a, r) for a, r in found if r is not None]


@functools.lru_cache(maxsize=8)
def _filter(shape: tuple, axis: int, weights: tuple, device: torch.device):
    """The product that multiplies the k-space lines along ``axis`` of ``shape`` by
    ``weights``.  Kept, as slices and frames ask for the same one."""
    lines = torch.tensor(weights, dtype=torch.float32, device=device)
    F = FFT(shape, axes=(axis,))
    return F.H @ Diagonal(lines.reshape(-1, *(1,) * (-axis - 1)), shape) @ F


def _filtered(image: torch.Tensor, axis: int, weights: torch.Tensor):
    """``image`` with its k-space lines along ``axis`` multiplied by ``weights``:
    transforms along that axis alone, as they cancel along the others."""
    shape = image.shape[axis:] if image.dim() + axis < 2 else image.shape[axis - 1 :]
    return _filter(tuple(shape), axis, tuple(weights.tolist()), image.device)(image)


def partial_fourier_phase(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The phase of ``image`` at the resolution that both halves of k-space have,
    with unit magnitude: what ``mr.RealImage`` and ``mr.Sense(phase=)`` take.

    ``image`` is reconstructed from partial Fourier data, with leading axes
    (frames, slices) or without; ``mask``, over its last axes, is one where
    k-space was sampled.  Only lines whose mirror image lies in the acquired
    range too are kept, along every axis that has an end left out.
    """
    for axis, (first, last) in _left_out(image, mask):
        n = mask.shape[axis]
        kept = torch.zeros(n)
        kept[first : last + 1] = 1
        image = _filtered(image, axis, kept * _mirrored(kept))
    return _unit(image)


def _mirrored(lines: torch.Tensor) -> torch.Tensor:
    """The lines of a centred axis at the opposite frequencies: line ``i`` mirrors
    line ``2 (n // 2) - i``."""
    return lines.flip(0).roll(1 - len(lines) % 2)


def _unit(x: torch.Tensor) -> torch.Tensor:
    size = x.abs()
    return torch.where(size > 0, x / size.clamp(min=1e-38), 1.0)


#: Voxels homodyne takes at a time, in whole slices or frames.  Four slices of 240 x
#: 240, 4 cores: 3.3 ms and 6 MiB one at a time, 2.8 and 6 two at a time, 2.7 and 9
#: together.
AT_ONCE = 1 << 17


def _few_at_once(f, image: torch.Tensor, own: int) -> torch.Tensor:
    """``f`` of the entries of the axes in front of the last ``own``, a few after
    the other, which bounds what it holds on the way; all together where a
    derivative is asked for."""
    size = max(1, AT_ONCE // max(1, math.prod(image.shape[-own:])))
    if math.prod(image.shape[:-own]) <= size or (
        torch.is_grad_enabled() and image.requires_grad
    ):
        return f(image)
    out = torch.empty_like(image, memory_format=torch.contiguous_format)
    into, given = (t.flatten(0, -own - 1).split(size) for t in (out, image))
    for y, x in zip(into, given, strict=True):
        y.copy_(f(x))
    return out


def _seen_real(whole: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """The real part of ``whole`` without the phase of ``seen``, in a complex
    tensor: ``RealImage(_unit(seen)).H(whole)`` with neither phase nor product
    written out in full."""
    size = seen.abs()
    parts = torch.view_as_real(whole), torch.view_as_real(seen)
    real = parts[0][..., 0] * parts[1][..., 0]
    real = real.addcmul(parts[0][..., 1], parts[1][..., 1])
    real = torch.where(size > 0, real / size.clamp(min=1e-38), parts[0][..., 0])
    return torch.complex(real, torch.zeros_like(real))


def _homodyne_lines(n: int, fraction: float, ramp: float):
    """BART's ``homodyne_filter`` for data that end at ``fraction * n``, with
    nothing taken from beyond, and the centre lines of its ``estimate_phase``."""
    fraction = ctypes.c_float(fraction).value  # as BART rounds it
    begin, end = n * (1 - fraction), n * fraction
    p = torch.arange(n, dtype=torch.float64)
    slope = 2 * (ramp - 1) / (end - begin) * (p - end) + ramp
    weights = torch.where(p < begin, 2.0, torch.where(p < end, slope, 0.0))
    count = int((fraction - 0.5) * n)
    centre = torch.zeros(n)
    centre[n // 2 - count // 2 :][:count] = 1
    return weights, centre


def homodyne(
    image: torch.Tensor,
    mask: torch.Tensor,
    *,
    ramp: float = 0.0,
    phase: torch.Tensor | None = None,
) -> torch.Tensor:
    """Homodyne reconstruction of partial Fourier data, BART's ``homodyne -I -C``.

    The lines without a mirror image count twice, those around the centre
    along a ramp, and the real part is taken once the phase of the centre is
    removed: one pass, where ``mr.pocs`` and ``mr.Sense(phase=)`` iterate and
    keep the samples as measured.  The answer is real, in a complex tensor.

    Parameters
    ----------
    image : complex tensor ``(.., *shape)``
        The coils combined, what was not sampled left at zero or unfolded by
        parallel imaging.  Leading axes (frames, slices) are done one by one.
    mask : tensor ``shape``
        One where k-space was sampled.  The axes with an end left out, at
        either side, are found from it; an image without any is returned as
        it is.
    ramp : float
        BART's ``-r``: 0 a ramp over the centre, 1 a constant.
    phase : tensor ``shape``, optional
        The phase to remove, of unit magnitude, for a mask with one end left out;
        by default that of the centre lines.
    """
    axes = _left_out(image, mask)
    if phase is not None and len(axes) > 1:
        raise ValueError("a phase goes with one axis that has an end left out")
    for axis, (first, last) in axes:
        n = mask.shape[axis]
        missing = max(first, n - 1 - last)
        if 2 * missing >= n:
            raise ValueError(f"less than half of the {n} lines of axis {axis}")
        weights, centre = _homodyne_lines(n, (n - missing) / n, ramp)
        if first > n - 1 - last:
            weights, centre = _mirrored(weights), _mirrored(centre)
        if phase is None:
            if not bool(centre.any()):
                raise ValueError(f"no lines around the centre of axis {axis}")
            image = _few_at_once(
                lambda x, a=axis, w=weights, c=centre: _seen_real(
                    _filtered(x, a, w), _filtered(x, a, c)
                ),
                image,
                mask.dim(),
            )
        else:
            whole = _filtered(image, axis, weights)
            image = RealImage(phase, whole.shape).H(whole)
    return image
