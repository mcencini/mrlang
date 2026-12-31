"""Wavelet packing and boundary maps around generated decimated filter banks."""

from __future__ import annotations

import torch

from . import priors
from ._linop import Dwt
from ._stencil_operators import _check, _Routes, _shift
from ._wavelet import _PERIODIC


class Bank:
    """Periodic Dwt steps or an AnyWavelet analysis, transpose and synthesis."""

    def __init__(self, op):
        self.op = op
        self.ishape, self.oshape = op.ishape, op.oshape

    def __call__(self, x):
        return self._run(x, False, False)

    def H(self, x):
        return self._run(x, True, False)

    def inverse(self, x):
        if type(self.op) is Dwt:
            raise ValueError("an arbitrary bank has no certified inverse")
        return self._run(x, True, True)

    def _run(self, x, back, inverse):
        _check(x, self.oshape if back else self.ishape)
        if x.dtype != torch.complex64:
            raise ValueError("use complex64 wavelet inputs")
        op = self.op
        steps = getattr(op, "steps", None)
        if steps is None:
            if type(op) is Dwt:
                steps = [op]
            else:
                steps = list(reversed(op.factors))
        corner = tuple(slice(n) for n in self.ishape)
        out = x.new_zeros(self.oshape)
        if back:
            out.copy_(x)
        else:
            out[corner] = x
        for step in reversed(steps) if back else steps:
            axis = step.axis
            if type(step) is Dwt:
                extent = list(step.extents)
                if len(extent) != x.ndim:
                    raise ValueError("invalid wavelet extent")
                n = extent[axis]
                taps = step.filters
                high = n // 2
                periodic = True
                origin = None
            else:
                extent = list(step.extent[: x.ndim])
                n, high = step.n, step.high
                periodic = bool(op.modes[0] & _PERIODIC)
                start = 2 * op.taps * int(inverse)
                taps = x.real.new_tensor(op.filters[start : start + 2 * op.taps]).view(
                    2, -1
                )
                origin = 1
            if taps.ndim != 2 or len(taps) != 2 or taps.shape[1] % 2:
                raise ValueError("expected a two-band bank of even width")
            if len(extent) != x.ndim or any(
                not 0 < m <= s for m, s in zip(extent, out.shape, strict=True)
            ):
                raise ValueError("invalid wavelet extent")
            width = taps.shape[1]
            m = n // 2 if periodic else (n + width - 1) // 2
            extent[axis] = high + m if back else n
            source = tuple(slice(k) for k in extent)
            # Later levels overwrite the same corner. Preserve the source
            # version for derivatives and keep unused coefficient slots zero.
            line = out[source].clone()
            extent[axis] = n if back else high + m
            dest = tuple(slice(k) for k in extent)
            out[dest] = _bank(
                line, axis, n, m, high, taps, origin, periodic, back, inverse
            )
        return out[corner].contiguous() if back else out


def _bank(x, axis, n, m, high, taps, origin, periodic, back, inverse):
    width = taps.shape[1]
    fine = list(x.shape)
    fine[axis] = n
    if not periodic:
        # x[2*j + 1 - r], keeping both complete end stencils.
        left = width - 2
        origin += left
        fine[axis] = 2 * m + left
        p = torch.arange(-left, 2 * m, device=x.device)
        index = torch.where(p < 0, -1 - p, torch.where(p >= n, 2 * n - 1 - p, p))
    offsets = tuple(
        _shift(x.ndim, axis, r if origin is None else origin - r) for r in range(width)
    )
    routes = tuple(
        (band, 0, band * width + r) for band in range(2) for r in range(width)
    )
    stage = _Routes(
        (1, 2),
        offsets * 2,
        routes,
        ("periodic" if periodic else "zero",) * x.ndim,
        tuple(2 if a == axis else 1 for a in range(x.ndim)),
    )
    if not back:
        if not periodic:
            x = x.index_select(axis, index)
        bands = stage.apply(x.unsqueeze(0), taps.flatten(), tuple(fine))
        gap = list(x.shape)
        gap[axis] = high - m
        lo, hi = bands.narrow(axis + 1, 0, m).unbind()
        return torch.cat((lo, x.new_zeros(gap), hi), dim=axis)
    y = torch.stack((x.narrow(axis, 0, m), x.narrow(axis, high, m)))
    pad = list(y.shape)
    pad[axis + 1] = (fine[axis] + 1) // 2 - m
    if pad[axis + 1]:
        y = torch.cat((y, y.new_zeros(pad)), dim=axis + 1)
    result = stage.apply(y, taps.flatten(), tuple(fine), True)[0]
    if periodic:
        return result
    if inverse:
        return result.narrow(axis, left, n)
    fine[axis] = n
    return x.new_zeros(fine).index_add(axis, index, result)


class WaveletPrior:
    def __init__(self, p, shape):
        if p.randshift:
            raise ValueError("random shifts require the original prior")
        self.prior = p
        self.op = Bank(p.wavelet(shape))

    def transform(self, shape):
        if tuple(shape) != self.op.ishape:
            raise ValueError("wavelet shape mismatch")
        return None

    def __call__(self, x):
        p = self.prior
        return p.weight * priors._magnitude(self.op(x), p.joint_axes).sum()

    def prox(self, v, step):
        p = self.prior
        c = priors.soft_threshold(self.op(v), p.weight * step, p.joint_axes)
        return self.op.inverse(c)
