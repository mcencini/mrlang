"""Coil maps estimated together with an image or a signal model, and the
Look-Locker model: BART's ``moba`` and ``nlinv``.

The unknowns are one complex tensor, ``(maps + coils, *spatial)``: the
parameter maps of the signal model, then every coil's map as coefficients in
k-space, where a weight that grows with the frequency keeps it smooth::

    M = mr.LookLocker(times, (ny, nx), basis=basis)
    F = E @ mr.JointCoils(M, coils)             # E: an encoding of coil images
    x = mr.irgnm(F, y, F.initial(1.0), alpha=1.0, inner=...)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._algebra import hstack
from ._linop import Coils, LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator
from ._torchop import TorchOp


class LookLocker(NonlinearOperator):
    """Inversion recovery read by a train of small pulses: ``Mss - (Mss + M0)
    exp(-t R1*)`` at ``times``.  (BART ``src/moba/T1fun.c``.)

    From ``(3, *spatial)``, the maps ``R1*, Mss, M0`` (``R1*`` is real, the
    others complex), to ``(times, *spatial)``, or with ``basis`` ``(K, times)``
    to that many coefficient images: the signal is projected voxel by voxel
    and its samples are never stored.  :meth:`T1` gives the relaxation time.
    """

    #: Where R1* is: real, never negative.
    rates = (0,)

    def __init__(
        self,
        times: torch.Tensor | Sequence[float],
        spatial: Sequence[int],
        basis: torch.Tensor | None = None,
    ) -> None:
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

    def _curves(self, R1s: torch.Tensor, derivative: bool):
        """Per voxel, on the basis: 1, ``exp(-t R1*)`` and ``t exp(-t R1*)``."""
        t = self.times.to(R1s.device)
        B = None if self.basis is None else self.basis.to(R1s.device)
        one = torch.ones(len(t), device=R1s.device) if B is None else B.sum(1)
        flat = R1s.reshape(-1)
        decay = torch.empty(self.oshape[0], flat.numel(), device=flat.device)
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
        w = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
        w[:, 0] = slope
        w[:, 1] = one.reshape(-1, *(1,) * (x.dim() - 1)) - decay
        w[:, 2] = -decay
        real = RealPart(self.ishape, 1, x[1] + x[2])
        return self._signal(x, one, decay), Mix(w, self.ishape) @ real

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


def SmoothMaps(  # noqa: N802
    coils: int,
    spatial: Sequence[int],
    a: float = 880.0,
    b: float = 32.0,
    oversampling: float = 2.0,
    device: torch.device | str = "cpu",
) -> LinearOperator:
    """Coil maps ``(coils, *spatial)`` from as many weighted coefficients in
    k-space: ``W^-1`` with ``W = (1 + a |k|^2)^(b/2)``, ``|k|`` one at the
    width of k-space, then an inverse FFT on a grid ``oversampling`` times as
    wide.  The size of the coefficients is then a Sobolev norm of the maps.
    (BART ``src/noir/utils.c``, ``linop_noir_weights_create``.)"""
    spatial = tuple(spatial)
    narrow = (coils, *spatial)
    wide = [round(n * oversampling) for n in spatial]
    # The weights fall so fast that few frequencies about the centre matter
    # (62 x 62 of 384 x 384 with BART's defaults), and a transform of those is
    # quicker as a matrix per axis than as an FFT of the wide grid.
    least = 1e-8 ** (-2.0 / b)  # of 1 + a |k|^2, where the weight is 1e-8
    reach = math.sqrt((least - 1.0) / a) if a > 0 else math.inf
    block, matrices, squares = [], [], 0.0
    for i, (n, w) in enumerate(zip(spatial, wide, strict=True)):
        half = min(n // 2, math.ceil(min(reach, 1.0) * w))
        k = torch.arange(-half, min(half + 1, n - n // 2), dtype=torch.float64)
        block.append(slice(n // 2 + int(k[0]), n // 2 + int(k[-1]) + 1))
        r = torch.arange(n, dtype=torch.float64) - n // 2
        turns = torch.exp(2j * math.pi * torch.outer(r, k) / w) / math.sqrt(w)
        matrices.append(turns.to(device, torch.complex64))
        squares = squares + ((k / w) ** 2).reshape(-1, *(1,) * (len(spatial) - 1 - i))
    weights = ((1 + a * squares) ** (-b / 2)).to(device, torch.float32)
    inside = (slice(None), *block)

    def forward(c: torch.Tensor) -> torch.Tensor:
        m = c[inside] * weights
        for turns in matrices:  # the first axis goes last each time
            m = torch.tensordot(m, turns, dims=([1], [1]))
        return m.contiguous()

    def adjoint(m: torch.Tensor) -> torch.Tensor:
        for turns in matrices:
            m = torch.tensordot(m, turns.conj(), dims=([1], [0]))
        c = torch.zeros(narrow, dtype=m.dtype, device=m.device)
        c[inside] = m * weights
        return c

    return TorchOp(forward, narrow, narrow, adjoint=adjoint, name="SmoothMaps")


class JointCoils(NonlinearOperator):
    """The images of ``model`` as every coil sees them, by coil maps that are
    unknowns too: ``(maps + coils, *spatial) -> (coils, images, *spatial)``.

    ``smooth`` makes the maps from their coefficients: :func:`SmoothMaps` with
    BART's defaults.  The operator is bilinear in images and maps, and so are
    its derivatives: ``S J dx + s W dc``.
    """

    def __init__(
        self,
        model: NonlinearOperator,
        coils: int,
        smooth: LinearOperator | None = None,
    ) -> None:
        self.model, self.coils = model, int(coils)
        self.maps, *spatial = model.ishape
        self.smooth = SmoothMaps(coils, spatial) if smooth is None else smooth
        if tuple(self.smooth.oshape) != (coils, *spatial):
            raise ValueError(
                f"the coil maps are {(coils, *spatial)}, not {self.smooth.oshape}"
            )
        self.ishape = (self.maps + self.coils, *spatial)
        self.oshape = (self.coils, *model.oshape)

    def initial(self, *values: complex, device=None) -> torch.Tensor:
        """Every map at its value (one for all, if one is given), no coils."""
        x = torch.zeros(self.ishape, dtype=torch.complex64, device=device)
        for k in range(self.maps):
            x[k] = values[k if len(values) > 1 else 0]
        return x

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The parameter maps and the coil maps."""
        return x[: self.maps], self.smooth(x[self.maps :])

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        p, S = self.split(x)
        return S[:, None] * self.model._evaluate(p)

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
        A = hstack([Coils(S, images) @ J, seen @ self.smooth])
        return S[:, None] * s, A

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def __repr__(self) -> str:
        return f"JointCoils({self.model!r}, {self.coils} coils)"
