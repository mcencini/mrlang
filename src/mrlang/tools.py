"""Ready-made programs written with mrlang's operators and solvers alone.

    from mrlang import tools

    fit = tools.nlinv(y, (256, 256), traj)
    A = mr.Sense(fit.coils(), traj=traj)

Nothing in mrlang imports this module.

``nlinv`` finds coil maps and an image from the same data, as BART's does.
Image and coils are both unknown, the coils as a small block of k-space each
(``SmoothMaps``), which is what is returned: maps are made from it only where
an operator needs them, a coil at a time (``CoilKernels``).  By default the
fit sees the centre of k-space alone, on a grid of its size, as bartorch's
``nlinv_maps`` has it (src/bartorch/apps/_calibration.py); the blocks then
stand for maps of any size.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import torch

from ._algebra import Identity
from ._coils import CoilKernels, _resize_centre, kernels_to_maps
from ._encodings import DynamicNUFFT
from ._joint import JointCoils, SmoothMaps
from ._linop import FFT, LinearOperator, Mix, RealPart, Sampling
from ._model import irgnm
from ._nlop import NonlinearOperator

__all__ = ["CoilFit", "nlinv"]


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

    def rss(self) -> torch.Tensor:
        """The maps' root sum of squares, made a coil at a time."""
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
        ``normalized`` to a root sum of squares of one, by one real image."""
        scale = self.rss().clamp_(min=1e-12).reciprocal_() if normalized else None
        shape = self.spatial if image_shape is None else tuple(image_shape)
        return CoilKernels(self.kernels, shape, self.oversampling, scale)

    def maps(self, normalized: bool = True) -> torch.Tensor:
        """All of them written out, ``(coils, *spatial)``."""
        scale = self.rss().clamp_(min=1e-12).reciprocal_() if normalized else None
        return kernels_to_maps(
            self.kernels, self.spatial, oversampling=self.oversampling, scale=scale
        )


def nlinv(
    y: torch.Tensor,
    spatial: Sequence[int],
    traj: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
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
    y = y.to(torch.complex64)
    if traj is None:
        grid = tuple(n if size is None else min(size, n) for n in spatial)
        if mask is None:
            mask = (y != 0).any(0)
        mask = mask.expand(spatial).to(torch.float32)
        for axis, n in enumerate(grid):
            y = _resize_centre(y, axis + 1, n)
            mask = _resize_centre(mask, axis, n)
        y, mask = (y * mask)[:, None], mask.contiguous()
    else:
        grid = spatial
        if radius is not None:
            grid = tuple(min(2 * math.ceil(radius), n) for n in spatial)
            near = traj.square().sum(-1) <= radius**2
            y, traj = y[:, near], traj[near]
        y = y.reshape(coils, 1, -1).contiguous()
        traj = traj.reshape(-1, len(grid)).contiguous()
    # As smooth as on the whole grid.  (bartorch's _scaled_sobolev takes the
    # widest axis for all, as BART has one number; this is exact for each.)
    smooth = [a * (m / n) ** 2 for n, m in zip(spatial, grid, strict=True)]
    if oversampling is None:
        oversampling = 1.0 if traj is None else 2.0

    W = SmoothMaps(coils, grid, smooth, b, oversampling, y.device)
    G = JointCoils(_Image(grid, real, traj is not None), coils, W)
    if traj is None:
        axes = range(2, 2 + len(grid))
        F = FFT(G.oshape, axes=axes)
        E: LinearOperator = Sampling(mask, G.oshape) @ F
        size_of_data = float(torch.view_as_real(y).square().sum().sqrt())
    else:
        # The last steps look for what is left of the data once the image is
        # taken off, with little to hold them: a transform good to 1e-3 left the
        # image 2 % off on a CPU and 20 % on a card.  This one is no slower.
        E = DynamicNUFFT(traj[None], G.oshape, tolerance=1e-5, upsampling=2.0)
        # Off the grid BART's data are the gridded images.
        size_of_data = float(torch.view_as_real(E.H(y)).square().sum().sqrt())
    if size_of_data == 0:
        raise ValueError("no data at the centre of k-space")
    x = irgnm(
        *(E @ G, 100.0 / size_of_data * y, G.initial(1.0, device=y.device)),
        **dict(iters=iters, alpha=alpha, alpha_min=alpha_min, redu=redu),
        **dict(cg_iters=cg_iters, cg_tol=cg_tol),
    )
    # From the unitary transform of the small grid to that of the large one.
    grown = math.sqrt(math.prod(spatial) / math.prod(grid))
    found = CoilFit(x[:0], G.kernels(x), oversampling, grid)
    image = G.model(x[:1])[0] * found.rss() * (size_of_data / 100.0)
    return CoilFit(image, grown * found.kernels, oversampling, spatial)
