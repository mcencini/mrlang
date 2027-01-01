"""Coil maps estimated together with an image or a signal model, and the
Look-Locker model: BART's ``moba`` and ``nlinv``.

The unknowns are one complex tensor: the parameter maps of the signal model,
``(maps, *spatial)``, and after them every coil's map as a small block of
coefficients in k-space, where a weight that grows with the frequency keeps it
smooth.  The blocks of all coils lie one after the other in as few further
images as hold them, the ``pages`` (one, mostly)::

    M = mr.LookLocker(times, (ny, nx), basis=basis)
    F = E @ mr.JointCoils(M, coils)             # E: an encoding of coil images
    x = mr.irgnm(F, y, F.initial(1.0), alpha=1.0, inner=...)
"""

from __future__ import annotations

import copy
import functools
import math
import operator
import types
from collections.abc import Sequence

import torch

from . import _choices, _stream
from ._algebra import _Block, hstack
from ._apply import _by_score, _run
from ._between import Between
from ._call import extension
from ._linop import FFT, Coils, Joint, LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator, narrowed, refreshed, written_over
from ._nufft import NUFFT
from ._origin import noted
from ._precond import Voxelwise, WithinVoxels, _Within
from ._rounding import halves
from ._runtime import lines
from ._samples import Factors, FewSamples, FewSamplesNormal
from ._torchop import TorchOp


@functools.lru_cache(maxsize=16)
def _nodes(
    times: tuple[float, ...], tolerance: float
) -> tuple[list[int], torch.Tensor]:
    """The fewest of ``times`` from whose values ``exp(-t R)`` and ``t exp(-t R)``
    follow at all of them for every ``R`` from 0 up: which, and the numbers ``(few,
    times)`` that say how.  The root mean square error over the times is below
    ``tolerance``, that of the first in units of its value at 0, that of the second in
    those of its largest."""
    t = torch.tensor(times, dtype=torch.float64)
    ends = 1e-2 / float(t.max()), 50 / float(t[t > 0].min())
    R = torch.logspace(*(math.log10(v) for v in ends), 400, dtype=torch.float64)
    R = torch.cat([R.new_zeros(1), R])
    e = torch.exp(-t[:, None] * R)
    d = t[:, None] * e
    curves = torch.cat(
        [e / len(t) ** 0.5, d / torch.linalg.vector_norm(d, dim=0).max()], 1
    )

    def tried(at: list[int]) -> tuple[float, torch.Tensor]:
        C = torch.linalg.lstsq(curves[at].T, curves.T, driver="gelsd").solution
        off = curves - C.T @ curves[at]
        return float(torch.linalg.vector_norm(off, dim=0).max()), C

    at, left = [], curves
    while len(at) < len(t):  # the time the ones before say least of
        size = torch.linalg.vector_norm(left, dim=1)
        size[at] = -1
        at.append(int(size.argmax()))
        way = left[at[-1]] / torch.linalg.vector_norm(left[at[-1]])
        left = left - torch.outer(left @ way, way)
        at.sort()
        error, C = tried(at)
        if error > 20 * tolerance:
            continue
        moved = True
        while moved and error > tolerance:  # each a place on or back, if that is better
            moved = False
            for i, step in ((i, step) for i in range(len(at)) for step in (-1, 1)):
                other = [*at[:i], at[i] + step, *at[i + 1 :]]
                if not 0 <= at[i] + step < len(t) or len(set(other)) < len(at):
                    continue
                e_, C_ = tried(other)
                if e_ < error:
                    at, error, C, moved = other, e_, C_, True
        if error <= tolerance:
            break
        left = curves - curves @ torch.linalg.pinv(curves[at]) @ curves[at]
    return at, C.to(torch.float32)


class LookLocker(NonlinearOperator):
    """Inversion recovery read by a train of small pulses: ``Mss - (Mss + M0)
    exp(-t R1*)`` at ``times``.  (BART ``src/moba/T1fun.c``.)

    From ``(3, *spatial)``, the maps ``R1*, Mss, M0`` (``R1*`` is real, the
    others complex), to ``(times, *spatial)``, or with ``basis`` ``(K, times)``
    to that many coefficient images: the signal is projected voxel by voxel
    and its samples are never stored.  :meth:`T1` gives the relaxation time.

    ``interpolate``, for the fit of a volume with unknown coils (:class:`JointCoils`)
    where every image has samples of its own: only the images at a few of the times
    are transformed, and the samples of the others interpolated between them, for
    every ``R1*`` to within this part of the signal.  3e-4 takes 8 of 40 times over
    4 s.  A T1 fit at 192^3 on an A40, begun on two smaller grids: 18.9 to 7.8 s, 3366
    and 3504 MiB, T1 of each tissue within 0.4 %.  Unlike a ``basis`` this keeps nothing
    out of the solution.
    """

    #: Where R1* is: real, never negative.
    rates = (0,)

    def __init__(
        self,
        times: torch.Tensor | Sequence[float],
        spatial: Sequence[int],
        basis: torch.Tensor | None = None,
        interpolate: float | None = None,
    ) -> None:
        if interpolate is not None and not interpolate > 0:
            raise ValueError(
                f"interpolate is a tolerance above zero, not {interpolate}"
            )
        self.interpolate = interpolate
        self.times = torch.as_tensor(times, dtype=torch.float32).reshape(-1)
        self.basis = basis
        if basis is not None and basis.shape[-1] != len(self.times):
            raise ValueError(
                f"a basis is (coefficients, {len(self.times)} times), "
                f"not {tuple(basis.shape)}"
            )
        images = len(self.times) if basis is None else basis.shape[0]
        self.ishape = (3, *spatial)
        self.oshape = (images, *spatial)

    def _few(self) -> tuple[LookLocker, torch.Tensor] | None:
        """This model at the few times of ``interpolate``, and the numbers that make all
        images of its own; None where that saves little."""
        if self.interpolate is None or self.basis is not None:
            return None
        at, C = _nodes(tuple(self.times.tolist()), float(self.interpolate))
        if 2 * len(at) > len(self.times):
            return None
        few = copy.copy(self)
        few.times, few.oshape = self.times[at], (len(at), *self.oshape[1:])
        few.interpolate = None
        return few, C

    def _voxels(self, axis: int, at: int, count: int):
        return narrowed(self, axis, count)

    def _curves(self, R1s: torch.Tensor, derivative: bool):
        """Per voxel, on the basis: 1, ``exp(-t R1*)`` and ``t exp(-t R1*)``."""
        t = self.times.to(R1s.device)
        B = None if self.basis is None else self.basis.to(R1s.device)
        one = R1s.new_ones(len(t)) if B is None else B.sum(1)
        flat = R1s.reshape(-1)
        decay = flat.new_empty(self.oshape[0], flat.numel())
        slope = torch.empty_like(decay) if derivative else None
        # A few voxels at a time: all their samples are held at once.
        for i in range(0, flat.numel(), 1 << 14):
            part = slice(i, i + (1 << 14))
            e = torch.exp(-t[:, None] * flat[None, part])
            decay[:, part] = e if B is None else B @ e
            if derivative:
                e *= t[:, None]
                slope[:, part] = e if B is None else B @ e
        shape = (-1, *R1s.shape)
        return (
            one,
            decay.reshape(shape),
            slope if slope is None else slope.reshape(shape),
        )

    def _signal(self, x: torch.Tensor, one, decay) -> torch.Tensor:
        flat = one.reshape(-1, *(1,) * (x.dim() - 1))
        return x[1] * flat - (x[1] + x[2]) * decay

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        one, decay, _ = self._curves(x[0].real, False)
        return self._signal(x, one, decay)

    def _evaluate_and_linearize(self, x: torch.Tensor):
        x = x.detach()
        one, decay, slope = self._curves(x[0].real, True)
        J = torch.empty(self.oshape[0], *self.ishape, dtype=x.dtype, device=x.device)
        torch.mul(slope, x[1] + x[2], out=J[:, 0])
        J[:, 1] = one.reshape(-1, *(1,) * (x.dim() - 1)) - decay
        J[:, 2] = -decay
        y = self._signal(x, one, decay)
        return y, Mix(J, self.ishape) @ RealPart(self.ishape, 1)

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        if not 1 <= len(self.ishape) - 1 <= 3:  # the ranks that have kernels
            return self._evaluate_and_linearize(x)
        # Real but for the factor of the first column, and in half precision.
        x = x.detach()
        one, decay, slope = self._curves(x[0].real, True)
        shape = (self.oshape[0], *self.ishape)
        w = written_over(J, shape, torch.bfloat16)
        if w is None:
            w = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
            J = None
        w[:, 0] = slope
        w[:, 1] = one.reshape(-1, *(1,) * (x.dim() - 1)) - decay
        w[:, 2] = -decay
        y, scale = self._signal(x, one, decay), x[1] + x[2]
        if J is not None:
            return y, refreshed(J, scale)
        return y, Mix(w, self.ishape) @ RealPart(self.ishape, 1, scale)

    def _made_of(self, x: torch.Tensor) -> tuple[Factors, LinearOperator] | None:
        """The signal and its derivative with nothing of the size of the series:
        the decays are computed where they are used.  And what follows the
        derivative, the same for every image (``FrameByFrame``)."""
        if self.basis is not None:
            return None
        x = x.detach().resolve_conj()
        # Of the unknowns for each image: a + b exp(-t R1*).
        a = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32).expand(
            len(self.times), 3
        )
        b = torch.tensor([0.0, -1.0, -1.0], dtype=torch.float32).repeat(
            len(self.times), 1
        )
        b[:, 0] = self.times
        w = Factors(x, a, b, self.times, x[:1].real)
        return w, RealPart(self.ishape, 1, x[1] + x[2])

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def T1(self, x: torch.Tensor, delay: float = 0.0, threshold: float = 0.0):
        """``M0 / (Mss R1*) + 2 delay`` where ``|Mss|`` reaches ``threshold``,
        zero elsewhere.  (BART ``src/looklocker.c``.)"""
        R1s, Mss, M0 = x[0].abs(), x[1].abs(), x[2].abs()
        T1 = M0 / (Mss * R1s) + 2 * delay
        return torch.where((Mss < threshold) | ~T1.isfinite(), 0.0, T1)

    def __repr__(self) -> str:
        return f"LookLocker({len(self.times)} times)"


class LookLockerT1(LookLocker):
    """:class:`LookLocker` in the relaxation rate itself and what the readout
    adds to it: ``M0 (q - (1 + q) exp(-t R1*))`` with ``R1* = R1 + R1'`` and
    ``q = R1 / R1*``.  (Roeloffs et al., Int J Imaging Syst Technol 2016;
    BART ``src/moba/T1phyfun.c``, ``moba -P``.)

    From ``(3, *spatial)``, the maps ``R1'``, ``R1`` (real, in 1/s) and ``M0``.
    The first counts from its value ``-log(cos(flip)) / tr`` for the nominal
    ``flip`` angle in radians, in units of ``scale``.  It follows the flip angle
    and is smooth, ``M @ mr.SmoothUnknown(M.ishape, 0)``; :meth:`flip` gives
    that angle.  ``basis`` as in :class:`LookLocker`."""

    def __init__(
        self,
        times: torch.Tensor | Sequence[float],
        spatial: Sequence[int],
        *,
        tr: float,
        flip: float,
        scale: float = 1.0,
        basis: torch.Tensor | None = None,
        interpolate: float | None = None,
    ) -> None:
        super().__init__(times, spatial, basis, interpolate)
        self.tr, self.scale = float(tr), float(scale)
        self.nominal = -math.log(math.cos(flip)) / self.tr

    def _rates(self, x: torch.Tensor):
        """``R1``, ``1 / R1*`` and ``R1*``."""
        R1 = x[1].real
        R1s = R1 + self.nominal + self.scale * x[0].real
        # Never on the voxels of a sound fit; BART's division has it, too.
        return R1, R1s / (R1s * R1s + 1e-8), R1s

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        R1, over, R1s = self._rates(x)
        one, decay, _ = self._curves(R1s, False)
        q = R1 * over
        flat = one.reshape(-1, *(1,) * (x.dim() - 1))
        return x[2] * (q * flat - (1 + q) * decay)

    def _derivative(self, x: torch.Tensor, real: bool, J=None):
        x = x.detach()
        R1, over, R1s = self._rates(x)
        one, decay, slope = self._curves(R1s, True)
        q = R1 * over
        M0 = 1.0 if real else x[2]
        shape = (self.oshape[0], *self.ishape)
        dtype = torch.bfloat16 if real else x.dtype
        w = written_over(J, shape, dtype)
        if w is None:
            w, J = torch.empty(shape, dtype=dtype, device=x.device), None
        # By R1' at a fixed R1, by R1, and by M0; an image at a time.
        y = torch.empty(self.oshape, dtype=x.dtype, device=x.device)
        for t, of_one in enumerate(one.tolist()):
            signal = q * of_one - (1 + q) * decay[t]
            risen = (of_one - decay[t]) * over
            slow = slope[t].mul_(1 + q).sub_(risen * q)
            w[t, 0] = self.scale * M0 * slow
            w[t, 1] = M0 * slow.add_(risen)
            w[t, 2] = signal
            y[t] = x[2] * signal
        if J is not None:
            return y, refreshed(J, x[2] if real else None)
        # A copy: the next derivative is written over this one, and ``x`` is not ours.
        R = RealPart(self.ishape, 2, x[2].clone() if real else None)
        return y, Mix(w, self.ishape) @ R

    def _evaluate_and_linearize(self, x: torch.Tensor):
        return self._derivative(x, False)

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        # Real but for the amplitude, and in half precision.
        return self._derivative(x, 1 <= len(self.ishape) - 1 <= 3, J)

    def _made_of(self, x: torch.Tensor) -> tuple[Factors, LinearOperator] | None:
        # That of LookLocker at (R1*, q M0, M0), and what these change by.
        x = x.detach().resolve_conj()
        R1, over, R1s = self._rates(x)
        q, M0 = R1 * over, x[2]
        made = super()._made_of(torch.stack([R1s.to(x.dtype), q * M0, M0]))
        if made is None:
            return None
        J = torch.zeros((3, 3, *x.shape[1:]), dtype=x.dtype, device=x.device)
        J[0, 1] = (1 + q) * M0  # by R1, and by R1' in its units
        J[0, 0] = self.scale * J[0, 1]
        J[1, 0] = -self.scale * q * over * M0
        J[1, 1] = (1 - q) * over * M0
        J[1, 2] = q
        J[2, 2] = 1.0
        return made[0], Mix(J, self.ishape) @ RealPart(self.ishape, 2)

    def T1(self, x: torch.Tensor, delay: float = 0.0, threshold: float = 0.0):
        """``1 / R1 + delay`` where ``|M0|`` reaches ``threshold``, zero
        elsewhere."""
        T1 = 1 / x[1].real + delay
        return torch.where((x[2].abs() < threshold) | ~T1.isfinite(), 0.0, T1)

    def flip(self, x: torch.Tensor) -> torch.Tensor:
        """The flip angle in radians, from the maps ``x`` themselves (after the
        ``SmoothUnknown``).  (BART ``src/moba/recon.c``.)"""
        added = (self.nominal + self.scale * x[0].real).clamp_min(0)
        return torch.arccos(torch.exp(-self.tr * added))

    def __repr__(self) -> str:
        return f"LookLockerT1({len(self.times)} times)"


@noted
def SmoothMaps(  # noqa: N802
    coils: int,
    spatial: Sequence[int],
    a: float | Sequence[float | None] = 880.0,
    b: float = 32.0,
    oversampling: float = 2.0,
    device: torch.device | str = "cpu",
) -> LinearOperator:
    """Coil maps ``(coils, *spatial)`` from a small block of weighted
    coefficients in k-space, ``(coils, *block)``: ``W^-1`` with
    ``W = (1 + a |k|^2)^(b/2)``, ``|k|`` one at the width of k-space, then an
    inverse FFT on a grid ``oversampling`` times as wide.  The size of the
    coefficients is then a Sobolev norm of the maps.  ``a`` may be one number
    an axis, and None along the slices of a simultaneous multislice scan, whose
    maps have nothing to do with each other.  (BART ``src/noir/utils.c``,
    ``linop_noir_weights_create``.)

    The block holds the frequencies whose weight is above 1e-8 of the largest
    (BART's ``nlinv --ksens-dims``, found here from ``a`` and ``b``).
    ``kernels(c)`` gives them weighted: the maps' own spectra, as
    :class:`CoilKernels` takes them with this ``oversampling``."""
    spatial = tuple(spatial)
    wide = [round(n * oversampling) for n in spatial]
    # The weights fall so fast that few frequencies about the centre matter
    # (63 x 63 of 384 x 384 with BART's defaults), and a transform of those is
    # quicker as a matrix per axis than as an FFT of the wide grid.
    least = 1e-8 ** (-2.0 / b)  # of 1 + a |k|^2, where the weight is 1e-8
    each = (a,) * len(spatial) if isinstance(a, int | float) else tuple(a)
    block, matrices, squares = [], [], 0.0
    for i, (n, w, a) in enumerate(zip(spatial, wide, each, strict=True)):
        if a is None:  # a block for each place
            block.append(n)
            matrices.append(None)
            squares = squares + torch.zeros(n, *(1,) * (len(spatial) - 1 - i))
            continue
        reach = math.sqrt((least - 1.0) / a) if a > 0 else math.inf
        half = min(n // 2, math.ceil(min(reach, 1.0) * w))
        k = torch.arange(-half, min(half + 1, n - n // 2), dtype=torch.float64)
        block.append(len(k))
        r = torch.arange(n, dtype=torch.float64) - n // 2
        turns = torch.exp(2j * math.pi * torch.outer(r, k) / w) / math.sqrt(w)
        matrices.append(turns.to(device, torch.complex64))
        squares = squares + (a * (k / w) ** 2).reshape(
            -1, *(1,) * (len(spatial) - 1 - i)
        )
    weights = ((1 + squares) ** (-b / 2)).to(device, torch.float32)
    small = (coils, *block)
    held = {weights.device: (weights, matrices)}

    def on(device: torch.device):
        """The weights and matrices where the coefficients are."""
        if device not in held:
            held[device] = (
                weights.to(device),
                [None if t is None else t.to(device) for t in matrices],
            )
        return held[device]

    def forward(c: torch.Tensor) -> torch.Tensor:
        weights, matrices = on(c.device)
        m = c * weights
        for turns in matrices:  # the first axis goes last each time
            if turns is None:
                m = m.movedim(1, -1)
            else:
                m = torch.tensordot(m, turns, dims=([1], [1]))
        return m.contiguous()

    def adjoint(m: torch.Tensor) -> torch.Tensor:
        weights, matrices = on(m.device)
        for turns in matrices:
            if turns is None:
                m = m.movedim(1, -1)
            else:
                m = torch.tensordot(m, turns.conj(), dims=([1], [0]))
        return m * weights

    W = TorchOp(forward, small, (coils, *spatial), adjoint=adjoint, name="SmoothMaps")
    W._smooth_tables = on
    W.each = forward, adjoint  # of any number of coils
    W.kernels = lambda c: c * on(c.device)[0]
    W.oversampling = oversampling

    def on_grid(other: Sequence[int]) -> LinearOperator:
        """As smooth maps on another grid of the same field of view: the same
        coefficients, but for the factor between unitary transforms."""
        a = [
            None if v is None else v * (m / n) ** 2
            for v, m, n in zip(each, other, spatial, strict=True)
        ]
        return SmoothMaps(coils, other, a, b, oversampling, device)

    W.on_grid = on_grid
    return W


@noted
def SmoothUnknown(
    shape: Sequence[int],
    at: int,
    a: float | Sequence[float | None] = 440.0,
    b: float = 20.0,
) -> LinearOperator:
    """Unknowns ``(maps, *spatial)`` of which map ``at`` is smooth: it is made
    from a block of its k-space under the weights of :func:`SmoothMaps`, which
    takes the first places of its image.  In front of a model, ``M @
    mr.SmoothUnknown(M.ishape, 2)``, as BART's ``moba`` has fields and flip
    angles; such a map starts at zero.  ``a`` as in :func:`SmoothMaps`: None along
    slices that are excited together."""
    shape = tuple(shape)
    W = SmoothMaps(1, shape[1:], a, b)
    block = tuple(W.ishape)
    size = math.prod(block)

    def forward(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[at] = W(x[at].reshape(-1)[:size].reshape(block))[0]
        return out

    def adjoint(y: torch.Tensor) -> torch.Tensor:
        out = y.clone()
        out[at] = 0
        out[at].view(-1)[:size] = W.H(y[at][None].contiguous()).reshape(-1)
        return out

    made = TorchOp(forward, shape, shape, adjoint=adjoint, name="SmoothUnknown")
    made.smooth = at
    return made


class JointCoils(NonlinearOperator):
    """The images of ``model`` as every coil sees them, by coil maps that are
    unknowns too: ``(maps + pages, *spatial) -> (coils, images, *spatial)``.

    ``smooth`` makes the maps from their coefficients: :func:`SmoothMaps` with
    BART's defaults.  Those fill the first places of the last ``pages`` images
    of the unknowns; the places behind them count for nothing and stay as
    they are.  ``slices``: the first spatial axis is of slices excited together,
    and each has coil maps of its own (BART's ``moba -M``); the images then go
    through ``DynamicNUFFT(..., slice_phase=)``.  The operator is bilinear in images
    and maps, and so are
    its derivatives: ``S J dx + s W dc``.
    """

    def __init__(
        self,
        model: NonlinearOperator,
        coils: int,
        smooth: LinearOperator | None = None,
        slices: bool = False,
    ) -> None:
        self.model, self.coils, self.slices = model, int(coils), bool(slices)
        self.maps, *spatial = model.ishape
        if smooth is None:
            each = [880.0] * len(spatial)
            smooth = SmoothMaps(coils, spatial, [None, *each[1:]] if slices else each)
        self.smooth = smooth
        if tuple(self.smooth.oshape) != (coils, *spatial):
            raise ValueError(
                f"the coil maps are {(coils, *spatial)}, not {self.smooth.oshape}"
            )
        self._block = tuple(self.smooth.ishape)
        self.pages = -(-math.prod(self._block) // math.prod(spatial))
        self.ishape = (self.maps + self.pages, *spatial)
        self.oshape = (self.coils, *model.oshape)

    def initial(self, *values: complex, device=None) -> torch.Tensor:
        """Every map at its value (one for all, if one is given), no coils."""
        x = torch.zeros(self.ishape, dtype=torch.complex64, device=device)
        for k in range(self.maps):
            x[k] = values[k if len(values) > 1 else 0]
        return x

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The parameter maps and the coil maps."""
        return x[: self.maps], self.smooth(self.coefficients(x))

    def coefficients(self, x: torch.Tensor) -> torch.Tensor:
        """The coils' part of the unknowns, ``(coils, *block)``."""
        flat = x[self.maps :].reshape(-1)
        return flat[: math.prod(self._block)].view(self._block)

    def kernels(self, x: torch.Tensor) -> torch.Tensor:
        """The coil maps as small kernels in k-space, on a grid
        ``smooth.oversampling`` times as wide as the image."""
        return self.smooth.kernels(self.coefficients(x))

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        p, S = self.split(x)
        return S[:, None] * self.model._evaluate(p)

    def _recorded(self, x: torch.Tensor) -> torch.Tensor:
        p, S = self.split(x)
        return S[:, None] * self.model(p)

    def _evaluate_and_linearize(self, x: torch.Tensor):
        p, S = self.split(x.detach())
        return self._by_parts(S, *self.model._evaluate_and_linearize(p))

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        p, S = self.split(x.detach())
        return self._by_parts(S, *self.model._approximate(p, None))

    def _by_parts(self, S: torch.Tensor, s: torch.Tensor, J: LinearOperator):
        images = tuple(self.model.oshape)
        seen = TorchOp(
            lambda d: d[:, None] * s,
            tuple(S.shape),
            self.oshape,
            adjoint=lambda v: torch.einsum("k...,ck...->c...", s.conj(), v),
            name="Images",
        )
        block, pages = self._block, (self.pages, *self.ishape[1:])
        size = math.prod(block)

        def laid(c: torch.Tensor) -> torch.Tensor:
            x = torch.zeros(pages, dtype=c.dtype, device=c.device)
            x.view(-1)[:size] = c.reshape(-1)
            return x

        first = TorchOp(
            lambda x: x.reshape(-1)[:size].view(block),
            pages,
            block,
            adjoint=laid,
            name="Coefficients",
        )
        A = hstack([Coils(S, images) @ J, seen @ self.smooth @ first])
        return S[:, None] * s, A

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def __repr__(self) -> str:
        return f"JointCoils({self.model!r}, {self.coils} coils)"


class FrameByFrame:
    """A Gauss-Newton step of ``E @ JointCoils(model)`` where every image has
    an encoding of its own (``DynamicNUFFT``), some images at a time.

    Neither the images of all coils nor ``E^H y`` is ever held, which would be
    ``coils`` times a complex series each: what stays is the series, the
    model's derivative and the encodings' functions.
    """

    #: Bytes of coil images worked on at once, by device.  One by one they are
    #: too small to keep a card busy.  A processor that is not named here takes as
    #: many as its cores hold in the caches of their own.
    TOGETHER = {"cuda": 16 << 20}

    #: Where the derivative, the coil maps, the encodings and the adjoints of
    #: all images may be one line kernel (``Joint``), which is timed once against
    #: the images in groups (``_whole_pays``).  4 CPU cores, images of 192 x 192:
    #: 60 with 3 coils 53 ms against 67, 30 with 6 coils 127 against 68.  On a card
    #: (A40, 3 coils) 200 images took 40.1 ms against 21.4 in groups, 51 of 386 x 384
    #: 40.4 against 30.2, for 82 and 61 MiB less.
    FUSED = ("cpu",)
    CHOICE = "images of a fit"

    #: Bytes of one image of all coils from which on volumes are taken a coil at
    #: a time: then no more than one coil's map is held, made from its block of
    #: k-space for every pass.
    COILS = {"cpu": 4 << 20, "cuda": 64 << 20}

    def __init__(self, G: JointCoils, E: _Block, y: torch.Tensor) -> None:
        self.G, self.y = G, y
        self.terms, self.shape = E.terms, tuple(G.ishape)
        #: What a pass over the voxels reads and gathers: maps, and full coil maps.
        self.wide = (G.maps + G.coils, *G.ishape[1:])
        self._groups: list | None = None
        self._series: tuple | None = None
        self._density: list[float] | None = None
        #: The model at a few times, and the encoding of all images from those.
        self.between: tuple[NonlinearOperator, Interpolated] | None = None
        self._between_asked = False
        #: The encodings as tables, where every image has few samples.
        self.few: FewSamples | None = None
        inside = y.device.type != "cuda" or lines() is not None  # the kernels are there
        if inside and FewSamples.serves(E.terms, G.ishape[1:], y.device):
            self.few = FewSamples(E.terms)

    def series(self) -> LinearOperator | None:
        """``E^H E`` for all images, as one convolution, where it is used."""
        if self._series is None:
            N = None
            if self.y.device.type in self.FUSED and self._known() != "groups":
                from ._encodings import series_normal

                N = series_normal(self.terms, self.G.coils)
            self._series = (N,)
        return self._series[0]

    def fused(self, w, s, S, between: _FramedNormal) -> LinearOperator | None:
        """``J^H E^H E J`` but for what is the same for every image, as the
        one kernel it was compiled to; None where there is none."""
        from ._runtime import line_kernel

        N = self.series()
        if N is None:
            return None
        J = Joint(w, s, S)
        op = J.H @ N @ J
        if line_kernel(op, self.y.device) and self._whole_pays(op, between):
            self._groups = None  # what was tried
            return op
        self._series = (None,)  # nor its function
        return None

    def _case(self) -> tuple:
        """What tells this step from others in wisdom."""
        half = str(getattr(self.terms[0][1], "storage", None)), halves()
        name = self.terms[0][1]._name(), len(self.terms), self._count()
        return name, half, self.G.coils, self.shape

    def _known(self) -> str | None:
        """What was found before, when the function of all images need not be made."""
        ways = ["groups", "whole"]
        found = _choices.remembered(self.CHOICE, self._case(), ways, self.y.device)
        return found and found[0]

    def _whole_pays(self, op: LinearOperator, between: _FramedNormal) -> bool:
        """Whether one kernel for all images, ``op``, is faster than the images in
        groups: timed once, on the first group, from what the scores say."""
        device, coils = self.y.device, self.G.coils
        _, some, _, N = first = self._group(0, self._count())[0]
        times = len(self.terms) / some
        _, *spatial = self.G.model.ishape
        images = 8 * coils * some * math.prod(spatial)
        rate = _choices.processor().rate(images, torch.get_num_threads())
        each = N if isinstance(N, list) else [N]
        apart = sum(_by_score(one, None, device) for one in each)
        costs = {
            "whole": _choices.predicted(op, "lines", device),
            # The images are written and read once more on each side.
            "groups": times * (apart + 4 * images / rate),
        }

        def runs():
            z = _choices.example(op.ishape, torch.complex64, device, 4 * images)
            if z is None:
                return None
            out = torch.zeros_like(z)

            def in_groups():
                for _ in range(math.ceil(times)):
                    between.group(first, z, out)

            return {"whole": lambda: op(z), "groups": in_groups}

        # The one kernel has the zero-filled image of a coil for every thread.
        filled = 8 * math.prod(2 * n for n in spatial) * torch.get_num_threads()
        held = {"whole": filled, "groups": 2 * images}
        name = _choices.pick(self.CHOICE, self._case(), costs, runs, device, held=held)
        _choices._give_back(device)
        return name == "whole"

    @staticmethod
    def serves(G, E, y: torch.Tensor) -> bool:
        return (
            isinstance(G, JointCoils)
            and isinstance(E, _Block)
            and (E.iaxis, E.oaxis, E.inew, E.onew) == (1, 1, True, True)
            and y.dtype == torch.complex64
        )

    def groups(self) -> list[tuple[int, int, float, LinearOperator]]:
        """The first image of each, how many, and ``a E^H E`` of theirs: one
        operator for ``(coils, images, *spatial)``, or a list of one an image."""
        if self._groups is None:
            count = self._count()
            starts = range(0, len(self.terms), count)
            self._groups = [g for t in starts for g in self._group(t, count)]
        return self._groups

    def _room(self) -> int:
        """The bytes of coil images worked on at once."""
        kind = self.y.device.type
        if kind == "cpu" and kind not in self.TOGETHER:
            return torch.get_num_threads() * extension().core_cache()
        return self.TOGETHER.get(kind, 0)

    def _count(self) -> int:
        """How many images that is."""
        one = 8 * self.G.coils * math.prod(self.shape[1:])
        return max(1, min(self._room() // one, len(self.terms)))

    def _group(self, t: int, count: int) -> list:
        """The images from ``t`` on as one of ``groups``, or as one each."""
        terms = self.terms[t : t + count]
        a, N = terms[0][0], None
        if len(terms) > 1 and all(b == a for b, _ in terms):
            from ._encodings import items_normal

            # Made for this alone, as the group keeps a copy of them.
            alone = [A._normal() for _, A in terms]
            N = items_normal(alone, self.G.coils, self.shape[1:])
            if N is None:
                # The passes over the voxels together, not the encodings:
                # at 6 coils of 160 x 160 on an A40 they are a third of
                # the time, most of it launches of small kernels.
                N = alone
        if N is not None:
            return [(t, len(terms), abs(a) ** 2, N)]
        return [(t + i, 1, abs(b) ** 2, A.N) for i, (b, A) in enumerate(terms)]

    def interpolated(self) -> tuple[NonlinearOperator, Interpolated] | None:
        """The model at a few times and the encoding that goes with it, where the
        model asks for that and the coils can go one by one."""
        if not self._between_asked:
            self._between_asked = True
            few = getattr(self.G.model, "_few", lambda: None)()
            if few is not None and self._apart() and Interpolated.serves(self.terms):
                self.between = few[0], Interpolated(self.terms, few[1])
        return self.between

    def by_formula(self) -> bool:
        """Whether the kernels make the signal and its derivative from the maps
        in every pass, where the model has a formula for it.  Not where a line
        kernel for the whole reads them."""
        model, kind = self.G.model, self.y.device.type
        if not hasattr(model, "_made_of"):
            return False
        if self.few is not None or len(self.shape) != 3 or kind not in self.FUSED:
            return True
        return not isinstance(model, LookLocker) or self.series() is None

    def density(self) -> list[float]:
        """The mean of the diagonal of every image's ``E^H E``, by one product with
        phases at random."""
        if self._density is None and self.few is not None:
            energy = self.few.tables["energy"].reshape(len(self.terms), -1).sum(1)
            self._density = (energy / math.prod(self.shape[1:])).tolist()
        if self._density is None:
            like = self.y.new_empty((1, *self.shape[1:]))
            g = torch.Generator(like.device).manual_seed(1)
            turns = torch.rand(
                like.shape, generator=g, device=like.device, dtype=torch.float32
            )
            v = torch.polar(torch.ones_like(turns), turns.mul_(2 * math.pi))
            self._density = [
                abs(a) ** 2 * float(torch.vdot(v.flatten(), A.N(v).flatten()).real)
                for a, A in ((a, A._slab(1, None)) for a, A in self.terms)
            ]
            self._density = [d / v.numel() for d in self._density]
        return self._density

    def spectrum(self) -> torch.Tensor:
        """The mean of the images' ``E^H E`` as a number a point of k-space, whose
        centre is in the middle, and one on average: from the images of a point,
        faded out towards the edges, which leaves nothing below zero."""
        spatial = self.shape[1:]
        if self.few is not None or self.G.slices:
            raise NotImplementedError(
                "density= is for encodings of single images, one slice or volume each"
            )
        point = self.y.new_zeros((1, *spatial))
        point[(0, *(n // 2 for n in spatial))] = 1
        seen = torch.zeros_like(point)
        for a, A in self.terms:
            seen.add_(A._slab(1, None).N(point), alpha=abs(a) ** 2)
        for axis, n in enumerate(spatial, 1):
            fade = 1 - (
                torch.arange(n, device=seen.device, dtype=torch.float32) - n // 2
            ).abs() * (2 / n)
            seen *= fade.view(-1, *(1,) * (len(spatial) - axis))
        axes = tuple(range(1, len(spatial) + 1))
        d = FFT(seen.shape, axes=axes, centred=True)(seen).real[0].clamp(min=0)
        return d / d.mean()

    def _apart(self) -> bool:
        """Whether the coils can go one by one."""
        volume = self.few is None and len(self.shape) == 4
        return volume and hasattr(self.G.smooth, "each")

    def each_coil(self) -> bool:
        """Whether they do: in large volumes, and where few images stand for all."""
        room = 8 * self.G.coils * math.prod(self.shape[1:])
        large = room >= self.COILS.get(self.y.device.type, math.inf)
        return self._apart() and (large or self.interpolated() is not None)

    def _served(self, s: torch.Tensor | None, w) -> bool:
        """Whether there are kernels for the signals ``s`` and their derivative."""
        like = self.y.new_empty((1, *self.shape[1:]))
        return Between(s, w, like).served()

    def step(self, x: torch.Tensor, about: bool = False):
        """``J^H E^H (y - E F(x))`` and ``J^H E^H E J``, or None where the
        model's derivative is not a matrix per voxel.  ``about``: the first with
        ``J^H E^H E J x`` added.

        The coils enter linearly, so ``F(x) = J c`` for ``c`` the coils of ``x``
        without its maps, and ``F(x) - J x`` is ``J`` of its maps, negated."""
        model, s, made = self.G.model, None, None
        if self.by_formula():
            made = model._made_of(x[: self.G.maps])
        p = x[: self.G.maps]
        if made is None and halves() and self.each_coil() and hasattr(model, "_halves"):
            images = model._halves(p)
            if images is not None and self._served(images[0].amplitude, images[0].w):
                normal = _CoilByCoil(self, x, images[0], images[0].w, images[1])
                gradient = normal.gradient(self.y, x if about else None)
                images[0].round()
                return gradient, normal
        if made is not None:
            w, real = made
        else:
            s, J = model._framed_linearization(p)
            factors = J._factors()
            if len(factors) < 2 or type(factors[0]) is not Mix:
                return None
            # What follows the matrices is the same for every image.
            w = factors[0].weights
            real = functools.reduce(operator.matmul, factors[1:])
            if w.shape != (*s.shape[:1], *p.shape):
                return None
        if not self._served(s, w):
            return None
        if self.each_coil():
            normal = _CoilByCoil(self, x, s, w, real)
            return normal.gradient(self.y, x if about else None), normal
        S = self.G.smooth(self.G.coefficients(x))
        normal = _FramedNormal(self, S, s, w, real)
        out = torch.zeros(self.wide, dtype=p.dtype, device=p.device)

        def images_of() -> torch.Tensor:
            """What ``J`` takes to the images, or to what they are beyond ``J x``."""
            z = torch.zeros_like(out)
            if about:
                z[: normal.maps] = -real(p.contiguous())
            else:
                z[normal.maps :] = S
            return z

        if normal.fused is not None:
            out -= normal.fused(images_of())
            for t, (a, A) in enumerate(self.terms):
                r = A.H(self.y[:, t].contiguous()).mul_(a)
                normal.pass_(t, 1, 1.0, True, r, out)
            return normal.after(out, None), normal
        if normal.few is not None:
            y = self.y.transpose(0, 1)
            normal.few.misfit(images_of(), y, out)
            return normal.after(out, None), normal
        for t, count, scale, N in self.groups():
            apart = isinstance(N, list)
            if s is not None and not apart and not about:
                images = S[:, None] * s[t : t + count]
            else:
                z = images_of()
                shape = (count, len(S)) if apart else (len(S), count)
                images = p.new_empty((*shape, *S.shape[1:]))
                normal.pass_(t, count, 1.0, False, z, images, apart)
            r = normal.encoded(N, images).mul_(-scale)
            each = r if apart else r.unbind(1)
            for i, (a, A) in enumerate(self.terms[t : t + count]):
                each[i].add_(A.H(self.y[:, t + i].contiguous()), alpha=a)
            normal.pass_(t, count, 1.0, True, r, out, apart)
        return normal.after(out, None), normal


class Interpolated:
    """The encodings of a series whose images follow from a few: image ``t`` is
    ``sum_k C[k, t]`` times image ``k``.  Each of these is transformed once a coil and
    read at the samples of all images, which add up what each gives them.

    A convolution in their place holds a function for every pair of images on the
    doubled grid, and rounds it.  T1 fit at 192^3 on an A40: a product 270 ms for 434,
    but the whole fit no quicker, 7191 MiB for 3504 and T1 of 1.6 s off by 1.1 % for
    0.4.  So unless it was asked for, it is taken where those functions are at most
    `PART` of the memory that is free: on the smaller grids that a fit begins on."""

    PART = 1 / 16

    def __init__(self, terms, C: torch.Tensor) -> None:
        self.scale, A = terms[0]
        traj = torch.stack([A.traj for _, A in terms])
        weights = None
        if A.weights is not None:
            weights = torch.stack([A.weights for _, A in terms])
            weights = weights * math.prod(A.spatial) ** 0.5  # they hold the scale
        how = dict(tolerance=A.tolerance, upsampling=A.upsampling)
        how["toeplitz"] = A.asked
        if A.asked == "auto":
            pairs = len(C) * (len(C) + 1) // 2
            held = 2 * pairs * 2 ** len(A.spatial) * math.prod(A.spatial)
            if held > self.PART * _stream.available(traj.device):
                how["toeplitz"] = False
        shape, C = (1, len(C), *A.spatial), C.to(traj.device)
        self.E = NUFFT(traj, shape, weights=weights, basis=C, **how)
        #: Whether ``E^H E`` goes to the samples and back.
        self.gridded = _there_and_back(self.E) is not None

    @staticmethod
    def serves(terms) -> bool:
        """Whether the terms are transforms of as many samples, made alike."""
        a, first = terms[0]
        return all(
            b == a
            and type(A) is NUFFT
            and A.basis is None
            and A.traj.shape == first.traj.shape
            and (A.weights is None) == (first.weights is None)
            for b, A in terms
        )

    def samples(self) -> torch.Tensor:
        return self.E.traj.new_empty((1, *self.E.samples), dtype=torch.complex64)

    def each(self, adjoint: bool, v: torch.Tensor):
        """One function for each image in turn: of the image, which adds to the samples
        ``v`` (the first writes them) or is made of them."""
        n = self.E
        n._take_turn()
        scale = n._scale if n.weights is None else 1.0
        for k, w in n._rows():
            if n._points.kind == "cuda":
                how = dict(weights=w, scale=scale, add=k > 0 and not adjoint)
                yield lambda u, how=how: n._points.transform(adjoint, 1, u, v, **how)
            elif adjoint:
                yield lambda u, w=w: n._points.run(
                    True, 1, u, (v * w.conj()).mul_(scale)
                )
            else:
                yield lambda u, w=w, k=k: self._add(u, v, w * scale, k > 0)

    def _add(
        self, u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, add: bool
    ) -> None:
        made = torch.empty_like(v)
        self.E._points.run(False, 1, u, made)
        if add:
            v.addcmul_(made, w)
        else:
            torch.mul(made, w, out=v)


def _there_and_back(A: LinearOperator):
    """The two transforms that ``A.N`` is, or None where it is a convolution."""
    ends = A.N._factors()
    if len(ends) == 2 and all(type(f) is NUFFT for f in ends):
        return ends[1], ends[0]
    return None


def _within(
    normal, rss: torch.Tensor, precond: Voxelwise, ridge: float, recorded: bool
) -> tuple[WithinVoxels, float, float]:
    """``precond`` for a normal operator of :class:`FrameByFrame`, with ``ridge``
    more for the coils, and its ``rho`` and ``damping`` times the images' energy per
    voxel.  ``rss``: the squares of the coil maps together.  A step whose
    derivative is asked for is not damped, as that is the solution's."""
    (real, *rest), maps = normal.real._factors(), normal.maps
    # A smooth map's unknowns are no voxels of it: a number for them all.
    smooth = getattr(rest[0], "smooth", None) if len(rest) == 1 else None
    fits = type(real) is RealPart and real.scale is not None
    if not fits or (rest and smooth is None):
        raise NotImplementedError(
            "mr.Voxelwise is for signals that are an amplitude times a real "
            "function of the tissue"
        )
    if maps > _Within.MOST:
        raise NotImplementedError(f"mr.Voxelwise is for at most {_Within.MOST} maps")
    # In the order of `WithinVoxels`.
    order = [m for m in (*range(real.count, maps), *range(real.count)) if m != smooth]
    reals = sum(m < real.count for m in order)
    s = getattr(normal.s, "amplitude", normal.s)  # of `Halves`
    spectrum = None
    if precond.density:
        if smooth is not None:
            raise NotImplementedError("density= is not for models with a smooth map")
        spectrum = normal.spectrum()
        order = order[-reals:] + order[:-reals] if reals else order
    B = Between(s, normal.w, rss[None]).coupled(normal.density())
    energy, bend = float(B[-1].mean()), 0.0  # of the images themselves
    if smooth is not None:
        bent = B[smooth * (smooth + 3) // 2].view_as(rss) * rss
        if smooth < real.count:
            bent *= real.scale.abs().square_()
        bend = float(bent.mean())
    damping = precond.damping
    if damping is None:
        damping = 0.05 if smooth is None else 0.1
    rho, hold = precond.rho * energy, 0.0 if recorded else damping * energy
    shift = rho + hold
    apart = {} if smooth is None else {smooth: bend + shift + ridge}
    how = energy + shift + ridge, apart, rss, shift
    M = WithinVoxels(normal.ishape, B, order, reals, real.scale, *how, spectrum)
    return M, rho, hold


class _FramedNormal(LinearOperator):
    """``J^H E^H E J`` of :class:`FrameByFrame`."""

    _native = True
    _label = "some images at a time"

    def __init__(self, step: FrameByFrame, S, s, w, real: LinearOperator) -> None:
        self.S, self.s, self.w = S.resolve_conj().contiguous(), s, w
        self.images = step.G.oshape[1]
        if s is not None:
            self.s, self.w = (v.resolve_conj().contiguous() for v in (s, w))
        self.between = Between(self.s, self.w, self.S)
        self.real, self.maps, self.smooth = real, step.G.maps, step.G.smooth
        self.coefficients, self.wide = step.G.coefficients, step.wide
        self.density = step.density
        self.spectrum = step.spectrum
        known = s is None or step.few
        self.fused = None if known else step.fused(self.w, self.s, self.S, self)
        self.few = None
        if step.few:
            coils = len(self.S)
            self.few = FewSamplesNormal(step.few, coils, between=self.between)
        self.groups = [] if self.fused or self.few else step.groups()
        self.ishape = self.oshape = step.shape

    @property
    def H(self) -> LinearOperator:
        return self

    def pass_(self, t, count, factor: float, gather: bool, x, y, apart=False) -> None:
        """From ``x`` to ``y``: the unknowns to the images of all coils, ``(coils,
        images, *spatial)`` or, ``apart``, ``(images, coils, *spatial)``, or to
        ``gather`` from these."""
        ends = (y, x) if gather else (x, y)
        self.between(t, gather, *ends, factor, apart)

    @staticmethod
    def encoded(N, u: torch.Tensor) -> torch.Tensor:
        if isinstance(N, list):
            out = torch.empty_like(u)
            for one, a, b in zip(N, u, out, strict=True):
                b.copy_(one(a))
            return out
        return N(u.reshape(N.ishape)).reshape(u.shape)

    def before(self, x: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        """The real parts and the smooth maps, which are the same for every
        image; ``after`` is the adjoint."""
        z = x.new_empty(self.wide) if z is None else z
        z[: self.maps] = self.real(x[: self.maps].contiguous())
        z[self.maps :] = self.smooth(self.coefficients(x))
        return z

    def after(self, z: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
        out = z.new_empty(self.ishape) if out is None else out
        out[: self.maps] = self.real.H(z[: self.maps].contiguous())
        out[self.maps :] = 0
        c = self.smooth.H(z[self.maps :].contiguous())
        out[self.maps :].view(-1)[: c.numel()] = c.reshape(-1)
        return out

    def within(self, precond: Voxelwise, ridge: float, recorded: bool):
        """See ``_within``."""
        rss = self.S.abs().square().sum(0)
        return _within(self, rss, precond, ridge, recorded)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        z = self.before(x, None)
        whole = self.fused or self.few
        if whole is not None:
            return self.after(whole(z), None)
        out = torch.zeros_like(z)
        for group in self.groups:
            self.group(group, z, out)
        return self.after(out, None)

    def group(self, group: tuple, z: torch.Tensor, out: torch.Tensor) -> None:
        """What one of ``FrameByFrame.groups`` adds to ``out``."""
        t, count, scale, N = group
        coils, *spatial = self.S.shape
        apart = isinstance(N, list)
        shape = (count, coils) if apart else (coils, count)
        u = z.new_empty((*shape, *spatial))
        self.pass_(t, count, 1.0, False, z, u, apart)
        self.pass_(t, count, scale, True, self.encoded(N, u), out, apart)

    def _map_program(self, device):
        """Separable inverse DFTs, each on its original spatial axis.

        Use the same tables as SmoothMaps. Joining the parts gives the
        generated real projection and the coil transforms the correct offsets
        in the solver buffers, including the unused tail of the last page.
        """
        from . import _apply
        from ._algebra import block_diag
        from ._linop import Diagonal
        from ._shape import Extract, Reshape

        tables = getattr(self.smooth, "_smooth_tables", None)
        if tables is None or self.smooth.adjoint or type(self.real) is not RealPart:
            return None
        weights, matrices = tables(device)
        small = self.smooth.ishape
        pages = (self.ishape[0] - self.maps, *self.ishape[1:])
        n, full = math.prod(small), math.prod(pages)
        if n == full:
            read = Reshape(small, pages)
        else:
            read = (
                Reshape(small, (n,))
                @ Extract((0,), (n,), (full,))
                @ Reshape((full,), pages)
            )
        maps = Diagonal(weights, small) @ read
        for axis, turns in enumerate(matrices, 1):
            if turns is not None:
                maps = Mix(turns, maps.oshape, axis=axis) @ maps
        # All four products must be available before committing either end
        # to a program. Older catalogs can lack a matrix orientation.
        try:
            for op in (self.real, self.real.H, maps, maps.H):
                _apply._plan(op, device)
        except _apply.MissingKernel:
            return None
        return block_diag([self.real, maps])

    def _as_steps(self, program, x: int, y: int) -> None:
        """Use the same smooth map program in opposite directions."""
        pool = program.pool
        coils, spatial = self.S.shape[0], self.S.shape[1:]
        z, g = pool.temporary(self.wide), pool.temporary(self.wide)
        there = types.SimpleNamespace(ishape=self.ishape, oshape=self.wide)
        back = types.SimpleNamespace(ishape=self.wide, oshape=self.ishape)

        def seen(at: int, to: int, t, count, factor, gather, apart=False) -> None:
            ends = (to, at) if gather else (at, to)
            self.between.add_steps(program, *ends, t, count, gather, factor, apart)

        transform = self._map_program(pool.device)
        if transform is None:
            program.host(self.before, x, z, "the smooth coil maps", there)
        else:
            program._add(transform, x, z)
        if self.fused is not None:
            program._add(self.fused, z, g)
        else:
            program.clear(z, g, self.wide)
            if self.few is not None:
                program._add(self.few, z, g)
        apart = [len(N) for *_, N in self.groups if isinstance(N, list)]
        if apart:  # the images of a group, and each of them
            wide = (max(apart), coils, *spatial)
            u, r = pool.temporary(wide), pool.temporary(wide)
            each = pool.parts(u), pool.parts(r)
            for t, count, scale, N in self.groups:
                if isinstance(N, list):
                    seen(z, u, t, count, 1.0, False, True)
                    for one, a, b in zip(N, *each, strict=False):
                        program._add(one, a, b)
                    seen(r, g, t, count, scale, True, True)
            pool.free += [u, r]
        for t, count, scale, N in self.groups:
            if isinstance(N, list):
                continue
            u = pool.temporary((coils, count, *spatial))
            seen(z, u, t, count, 1.0, False)
            r = pool.temporary((coils, count, *spatial))
            program._add(N, u, r)
            seen(r, g, t, count, scale, True)
            pool.free += [u, r]
        if transform is None:
            program.host(self.after, g, y, "the smooth coil maps", back)
        else:
            program._add(transform.H, g, y)
        pool.free += [z, g]

    def _name(self) -> str:
        return "J.H @ N @ J"


class _CoilByCoil(LinearOperator):
    """``J^H E^H E J`` of :class:`FrameByFrame` one coil and a few images at a time,
    for volumes: beside the unknowns it holds a coil's map, its change, these images
    and one more, and the sums, whatever the number of coils; and the series ``s``
    with its derivative ``w`` where the kernels cannot make them (`Factors`)."""

    _native = True
    _label = "a coil and some images at a time"

    #: Images that a pass over the voxels takes together.  On a card it is as quick
    #: as the memory, and most of what it reads is the same for all images; each
    #: holds one more.
    TOGETHER = {"cpu": 1, "cuda": 4}

    def __init__(self, step: FrameByFrame, x, s, w, real: LinearOperator) -> None:
        G = step.G
        self.s, self.w, self.real, self.maps = s, w, real, G.maps
        self.between = None
        if s is not None:
            # An image at a time where the series is made of the derivative.
            self.s = s.resolve_conj().contiguous() if torch.is_tensor(s) else s
            self.w = w.contiguous()
        self.at, self.coefficients = G.coefficients(x).detach().clone(), G.coefficients
        self.there, self.back = G.smooth.each
        self.terms = [(a, A._slab(1, None)) for a, A in step.terms]
        self.density, self.spectrum = step.density, step.spectrum
        self.few = step.interpolated() if s is None else None
        if self.few is not None:  # what the passes read; `w` stays that of all images
            made = self.few[0]._made_of(x[: self.maps])[0]
            self.few = (
                self.few[1],
                Between(None, made, self.at.new_empty((1, *x.shape[1:]))),
            )
        self.together = self.TOGETHER.get(x.device.type, 1)
        self.ishape = self.oshape = step.shape

    @property
    def H(self) -> LinearOperator:
        return self

    def _pass(self, t: int, s, S, gather: bool, x, u, scale=1.0) -> None:
        """Between the maps ``x`` and the images ``u`` from ``t`` on.  ``s``: their
        signals, or the amplitude of `Halves`."""
        if s is None:  # the same for every coil and image but for the coil's map
            between = self.between = self.between or Between(None, self.w, S)
            between.S, at = S.flatten(1), t
        else:  # of the derivative the images from `t` on, as `s` has them
            between, at = Between(s, self.w[t:], S), 0
        between(at, gather, x, u[None], scale)

    def _signals(self, t: int, count: int):
        """What the pass is told of ``count`` signals from ``t`` on."""
        if self.s is None or torch.is_tensor(self.s):
            return None if self.s is None else self.s[t : t + count]
        if self.s.rest is None:
            return self.s.amplitude
        return torch.stack([self.s[i] for i in range(t, t + count)])

    def _sum(self, z: torch.Tensor, change=None, y=None):
        """``J^H E^H (E J - y)`` for the maps' part of ``z`` and the coils'
        ``change``, their blocks of k-space (None: there is none)."""
        if self.few is not None:
            return self._sum_of_few(z, change, y)
        spatial, terms = self.ishape[1:], self.terms
        out = torch.zeros_like(z)
        blocks = torch.empty_like(self.at)
        # What rounding left out of the signals is of the images alone.
        rest = getattr(self.s, "rest", None) if change is None else None
        # Where a normal operator goes to the samples and back, the data are taken
        # off there: two transforms an image and not three, and no array for
        # ``A^H y``.  Elsewhere that is one more, of a pass made once a step.
        ways = [] if y is None else [_there_and_back(A) for _, A in terms]
        apart = y is not None and None in ways
        most = 1 if apart else self.together
        # An image encoded is written where the one before it was.
        room = z.new_empty((most + 1, *spatial))
        groups = []
        for t, (a, _) in enumerate(terms):
            if groups and groups[-1][1] < most and abs(terms[t - 1][0]) == abs(a):
                groups[-1][1] += 1
            else:
                groups.append([t, 1])
        for c in range(len(self.at)):
            S = self.there(self.at[c : c + 1]).resolve_conj().contiguous()
            if change is self.at or rest is not None:
                z[self.maps :] = S
            elif change is not None:
                z[self.maps :] = self.there(change[c : c + 1])
            out[self.maps :] = 0
            for t, count in groups:
                s = begins = self._signals(t, count)
                if rest is not None:
                    begins = rest[t : t + count].float() * self.s.amplitude
                self._pass(t, begins, S, False, z, room[1 : count + 1])
                for i, (a, A) in enumerate(terms[t : t + count]):
                    to, u = room[i : i + 1], room[i + 1 : i + 2]
                    if y is None:
                        r = _run(A.N, u, out=to)
                    else:
                        # The number in front of the encoding is in `scale`.
                        d = y[c : c + 1, t + i]
                        if apart:
                            r = _run(A.N, u, out=to)
                            r = r - A.H(d.contiguous()) / a
                        else:
                            there, back = ways[t + i]
                            v = _run(there, u)
                            r = _run(back, v.sub_(d, alpha=1 / a), out=to)
                    if r.data_ptr() != to.data_ptr():
                        to.copy_(r)
                scale = abs(terms[t][0]) ** 2
                self._pass(t, s, S, True, out, room[:count], scale)
            blocks[c : c + 1] = self.back(out[self.maps :])
        return self._done(z, out), blocks

    def _done(self, z: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        done = z  # its memory
        done[: self.maps] = self.real.H(out[: self.maps].contiguous())
        done[self.maps :] = 0
        return done

    def _sum_of_few(self, z: torch.Tensor, change, y):
        """``_sum`` through the images at a few times (`Interpolated`)."""
        encoding, between = self.few
        count, spatial = len(encoding.E.basis), self.ishape[1:]
        gridded = encoding.gridded or y is not None
        some = min(self.together, count) if gridded else count
        out, blocks = torch.zeros_like(z), torch.empty_like(self.at)
        u, scale = z.new_empty((1, some, *spatial)), abs(encoding.scale) ** 2
        v = encoding.samples() if gridded else None
        for c in range(len(self.at)):
            S = self.there(self.at[c : c + 1]).resolve_conj().contiguous()
            between.S = S.flatten(1)
            if change is self.at:
                z[self.maps :] = S
            elif change is not None:
                z[self.maps :] = self.there(change[c : c + 1])
            out[self.maps :] = 0
            if gridded:
                for adjoint in (False, True):
                    if adjoint and y is not None:
                        v.sub_(y[c : c + 1], alpha=1 / encoding.scale)
                    each = encoding.each(adjoint, v)
                    for t in range(0, count, some):
                        images = u[:, : min(some, count - t)]
                        if not adjoint:
                            between(t, False, z, images, 1.0)
                        for image in images.unbind(1):
                            next(each)(image)
                        if adjoint:
                            between(t, True, out, images, scale)
            else:
                between(0, False, z, u, 1.0)
                r = _run(encoding.E.N, u)
                between(0, True, out, r.contiguous(), scale)
            blocks[c : c + 1] = self.back(out[self.maps :])
        return self._done(z, out), blocks

    def within(self, precond: Voxelwise, ridge: float, recorded: bool):
        """See ``_within``."""
        rss = torch.zeros(self.ishape[1:], dtype=torch.float32, device=self.at.device)
        for c in range(len(self.at)):
            rss += self.there(self.at[c : c + 1])[0].abs().square()
        return _within(self, rss, precond, ridge, recorded)

    def _wide(self, x: torch.Tensor | None) -> torch.Tensor:
        z = self.at.new_zeros((self.maps + 1, *self.ishape[1:]))
        if x is not None:
            z[: self.maps] = self.real(x[: self.maps].contiguous())
        return z

    def _packed(self, z: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        """The unknowns: the maps, and the coils in the places behind them."""
        if z.shape != self.ishape:
            wider = z.new_zeros(self.ishape)
            wider[: self.maps], z = z[: self.maps], wider
        self.coefficients(z).copy_(blocks)
        return z

    def gradient(self, y: torch.Tensor, about: torch.Tensor | None = None):
        """``J^H E^H (y - E F(x))``; ``about`` this ``x``: with ``J^H E^H E J x``."""
        if about is not None:
            return self._packed(*self._sum(self._wide(about).neg_(), None, y)).neg_()
        # A step from no maps to the maps themselves is the images.
        return self._packed(*self._sum(self._wide(None), self.at, y)).neg_()

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._packed(*self._sum(self._wide(x), self.coefficients(x)))

    def _name(self) -> str:
        return "J.H @ N @ J"
