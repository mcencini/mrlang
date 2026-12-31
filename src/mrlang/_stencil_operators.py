"""Opt-in correspondences from existing operators to mri.stencil forms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import torch

from . import priors
from ._linop import Gradient
from ._stencil import on_one, stencil


def _check(x, shape):
    if x.shape != shape or not on_one(x):
        raise ValueError(f"expected a field of shape {shape} on a processor or a card")


def _shift(rank, axis, distance):
    return tuple(distance if k == axis else 0 for k in range(rank))


@dataclass(frozen=True)
class _Routes:
    """One linear stage, keeping channel routes independent of weight values."""

    channels: tuple[int, int]
    offsets: tuple[tuple[int, ...], ...]
    routes: tuple[tuple[int, int, int], ...]
    boundary: tuple[str, ...]
    strides: tuple[int, ...]

    @property
    def reach(self):
        return tuple(
            (max(0, -min(col)), max(0, max(col)))
            for col in zip(*self.offsets, strict=True)
        )

    def apply(self, x, taps, fine, adjoint=False, **factors):
        return stencil(
            x,
            taps,
            self.offsets,
            channels=self.channels,
            routes=self.routes,
            periodic=tuple(mode == "periodic" for mode in self.boundary),
            clamp=tuple(mode == "clamp" for mode in self.boundary),
            strides=self.strides,
            input_spatial=fine,
            adjoint=adjoint,
            **factors,
        )


class _Differences:
    """Either G x, or the full packed (G x + v, E v) in one routed sum."""

    def __init__(self, gradient, pairs=()):
        axes, scales = gradient.axes, gradient.scales
        self.grid = gradient.ishape
        rank, d = len(self.grid), len(axes)
        if not d:
            raise ValueError("need a nonempty set of axes")
        inputs = d + 1 if pairs else 1
        outputs = d + len(pairs)
        self.ishape = (inputs, *self.grid) if pairs else self.grid
        self.oshape = outputs, *self.grid
        self.gradient = gradient
        self.packed = bool(pairs)
        offsets, routes, taps = [], [], []
        zero = (0,) * rank

        def add(i, j, offset, value):
            offsets.append(offset)
            routes.append((i, j, len(taps)))
            taps.append(value)

        def difference(i, j, k, scale):
            add(i, j, _shift(rank, axes[k], 1), scale * scales[k])
            add(i, j, zero, -scale * scales[k])

        for k in range(d):
            difference(k, 0, k, 1)
            if pairs:
                add(k, k + 1, zero, 1)
        for t, (i, j) in enumerate(pairs, d):
            if i == j:
                difference(t, i + 1, i, 1)
            else:
                difference(t, j + 1, i, math.sqrt(0.5))
                difference(t, i + 1, j, math.sqrt(0.5))
        self.stage = _Routes(
            (inputs, outputs),
            tuple(offsets),
            tuple(routes),
            ("periodic",) * rank,
            (1,) * rank,
        )
        self._taps = taps

    def __call__(self, x):
        _check(x, self.ishape)
        field = x if self.packed else x.unsqueeze(0)
        return self.stage.apply(field, x.real.new_tensor(self._taps), self.grid)

    def H(self, y):
        _check(y, self.oshape)
        values = self.stage.apply(y, y.real.new_tensor(self._taps), self.grid, True)
        return values if self.packed else values[0]

    def N(self, x):
        return self._normal(x, None)

    def weighted_normal(self, x, weights):
        """G.H W G with one real or complex weight per output channel and site."""
        _check(weights, self.oshape)
        if weights.dtype not in (x.dtype, x.real.dtype):
            raise ValueError("weights must match the field or its real component")
        return self._normal(x, weights)

    @cached_property
    def _gram(self):
        # Only for this unit-stride periodic map with fixed real taps.
        # Pair terms landing on the same output. A left term at d sends
        # the product back by -d, where its output weight must still be read.
        stage = self.stage
        incoming = [[] for _ in range(stage.channels[1])]
        for (out, inp, t), delta in zip(stage.routes, stage.offsets, strict=True):
            incoming[out].append((inp, self._taps[t], delta))
        shifts, routes, taps, at, channels = [], [], [], [], []
        for output, terms in enumerate(incoming):
            for i, left, d in terms:
                for j, right, e in terms:
                    routes.append((i, j, len(taps)))
                    taps.append(left * right)
                    shifts.append(tuple(b - a for a, b in zip(d, e, strict=True)))
                    at.append(tuple(-v for v in d))
                    channels.append(output)
        gram = _Routes(
            (stage.channels[0],) * 2,
            tuple(shifts),
            tuple(routes),
            stage.boundary,
            stage.strides,
        )
        return gram, taps, at, channels

    def _normal(self, x, w):
        _check(x, self.ishape)
        gram, taps, at, channels = self._gram
        field = x if self.packed else x.unsqueeze(0)
        # One gather per site. Keep duplicate faces even on tiny grids.
        opts = (
            {}
            if w is None
            else dict(
                factor=w.to(x.dtype), factor_offsets=at, factor_channels=(channels,)
            )
        )
        y = gram.apply(field, x.real.new_tensor(taps), self.grid, **opts)
        return y if self.packed else y[0]


class _Variation:
    """The existing penalty and split prox, with a generated transform."""

    def __init__(self, prior, shape):
        self.prior = prior
        transform = prior.transform(shape)
        self.packed = type(prior) is priors.TotalGeneralizedVariation
        self.op = (
            _Differences(transform.gradient, transform.pairs)
            if self.packed
            else _Differences(transform)
        )

    def transform(self, shape):
        if tuple(shape) != self.op.ishape:
            raise ValueError(f"expected primal shape {self.op.ishape}")
        return self.op

    def prox(self, v, step):
        return self.prior.prox(v, step)

    def __call__(self, x):
        y = self.op(x)
        p = self.prior
        if self.packed:
            return p._parts(y.shape)(y)
        joint = p._joint(y.ndim)
        return p.weight * p._placed(priors._magnitude(y, joint), joint).sum()


def as_stencil(op, *, shape=None):
    """Adapt an existing operator to generated stencil calls, explicitly.

    Gradient returns a callable with H, N and weighted_normal. Periodic
    Dwt and Wavelet have H. Give the original image shape for a TV, TGV
    or deterministic wavelet prior. The generated prior retains prox and
    transform for solver use. Pack the TGV primal with the image followed
    by all auxiliary fields on axis zero.
    Its measured-data normal must therefore act only on channel zero.
    Centred torch Conv1d/2d/3d and factorized MRLang convolutions return
    modules sharing the original parameters. A WCRR module exposes energy,
    gradient and both on complete real batches. These routes allow
    arithmetic reassociation. Use a matching bundle or the compiler.
    """
    from ._linop import Dwt
    from ._priors import Wavelet
    from ._stencil_wavelet import Bank, WaveletPrior

    if type(op) in (
        priors.TotalVariation,
        priors.TotalGeneralizedVariation,
        priors.Wavelet,
    ):
        if shape is None:
            raise ValueError("give the original image shape for a prior")
        if type(op) is priors.Wavelet:
            return WaveletPrior(op, tuple(shape))
        return _Variation(op, tuple(shape))
    if shape is not None:
        raise ValueError("shape is only for a prior")
    if type(op) in (Wavelet, Dwt):
        return Bank(op)
    if type(op) is Gradient:
        return _Differences(op)
    from . import nets
    from ._stencil_filters import Convolution, LearnedPotential

    if type(op) in (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, nets._Conv):
        return Convolution(op, type(op) is nets._Conv)
    if type(op) is nets.WCRR:
        return LearnedPotential(op)
    raise TypeError("no checked stencil correspondence for this operator")
