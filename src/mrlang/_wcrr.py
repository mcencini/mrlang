"""WCRR: a learned regularizer with its energy and gradient, for 3-D complex images.

From https://github.com/Shamachrist7/wcrr-noncartesian-3d-mri
(``reg_architecture/wcrr.py``, MIT; Wache et al., Magn Reson Med,
doi:10.1002/mrm.70632), with its parameter names and its weights.  Different here:

- filters are rotated, not the image, so nothing the size of the volume is copied;
- a volume goes through in slabs that give the same numbers as the whole;
- on a card, a kernel for so few channels takes the place of PyTorch's convolutions
  where nothing is recorded (runtime/cuda/potential.cuh);
- the energy is divided by the four orientations, as the gradient is (the original
  leaves that out where it returns both at once).
"""

from __future__ import annotations

import ctypes
import math
import pathlib
from collections.abc import Sequence

import torch
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch import nn

from ._networks import _check, _stream
from ._runtime import network_library

__all__ = ["WCRR"]

_ALL = slice(None)
_TURNS = (None, (-3, -2), (-3, -1), (-2, -1))  # planes of a quarter turn each


class _ZeroMean(nn.Module):
    def forward(self, w):
        return w - w.mean((1, 2, 3, 4), keepdim=True)


class _Scaling(nn.Module):
    """``exp(s(sigma)) / sigma`` per filter, with ``s`` piecewise linear."""

    def __init__(self, filters: int, knots: int, low: float, high: float) -> None:
        super().__init__()
        self.register_buffer("t_knots", torch.linspace(low, high, knots))
        self.s_at_knots = nn.Parameter(torch.zeros(1, knots, filters))

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        t, s = self.t_knots, self.s_at_knots[0]
        i = (torch.searchsorted(t, sigma) - 1).clamp(0, len(t) - 2)
        part = ((sigma - t[i]) / (t[i + 1] - t[i]))[:, None]
        values = torch.lerp(s[i], s[i + 1], part)
        return torch.exp(values) / (sigma[:, None] + 1e-5)


def _huber(x):
    """``x^2 / 2`` up to 1, then linear."""
    size = x.abs()
    return torch.where(size < 1, 0.5 * x * x, size - 0.5)


class WCRR(nn.Module):
    """A sum of potentials of filtered images: small, fast, with an energy to
    minimize, and as good a regularizer as much larger denoisers on 3-D brain data
    in its paper.  Use it as ``mr.priors.SmoothPrior(net, weight, sigma)``.

    ``WCRR.pretrained()`` has 8,377 parameters, from brain volumes of the
    Calgary-Campinas data (12 coils, 3 T), scaled as in its repository to values of
    order one, for noise levels ``sigma`` from 0.01 to 0.1.

    Parameters
    ----------
    channels
        Of the image (2: real and imaginary part), then of each convolution.
    kernel
        Extent of the filters of each convolution, odd.
    weak_convexity
        How far the energy may be from convex; at 1, with ``weight`` 1, denoising
        with it is still a convex problem.
    rotations
        Average over the filters and their quarter turns about each axis.
    """

    def __init__(
        self,
        channels: Sequence[int] = (2, 4, 8, 16),
        kernel: int = 3,
        *,
        weak_convexity: float = 1.0,
        rotations: bool = True,
        knots: int = 12,
        sigmas: tuple[float, float] = (0.01, 0.1),
    ) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError(f"the filters have an odd extent, not {kernel}")
        pairs = zip(channels[:-1], channels[1:], strict=True)
        self.filters = nn.Sequential(
            *[
                nn.Conv3d(i, o, kernel, padding=kernel // 2, bias=False)
                for i, o in pairs
            ]
        )
        parametrize.register_parametrization(self.filters[0], "weight", _ZeroMean())
        self.scaling = _Scaling(channels[-1], knots, *sigmas)
        self.beta = nn.Parameter(torch.tensor(4.0))
        self.weak_convexity, self.rotations = float(weak_convexity), bool(rotations)
        self.reach = (kernel // 2) * len(self.filters)  # of the filters together
        self._pad = kernel // 2
        self._made = None

    @classmethod
    def pretrained(cls) -> WCRR:
        """With the weights published with the paper."""
        net = cls()
        file = pathlib.Path(__file__).parent / "_weights" / "wcrr_calgary_campinas.pt"
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        return net.requires_grad_(False)

    # --- the filters -----------------------------------------------------------------

    def _forth(self, x, weights):
        for w in weights:
            x = F.conv3d(x, w, padding=self._pad)
        return x

    def _back(self, x, weights):
        for w in reversed(weights):
            x = F.conv_transpose3d(x, w, padding=self._pad)
        return x

    def _weights(self) -> list[torch.Tensor]:
        """The filters, scaled so that together they do not enlarge an image."""
        weights = [f.weight for f in self.filters]
        extent = 4 * self.reach + 1
        cin = weights[0].shape[1]
        # A point in each channel.  The original puts all of them in one image.
        points = weights[0].new_zeros(1, cin, extent, extent, extent)
        points[0, :, 2 * self.reach, 2 * self.reach, 2 * self.reach] = 1
        answer = self._back(self._forth(points, weights), weights)
        largest = torch.fft.fftn(answer.float()).abs().max()
        return [weights[0] / largest.sqrt(), *weights[1:]]

    def _oriented(self):
        weights = self._weights()
        for turn in _TURNS if self.rotations else _TURNS[:1]:
            yield weights if turn is None else [w.rot90(-1, turn) for w in weights]

    # --- energy and gradient ----------------------------------------------------

    def _levels(self, x, sigma):
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device)
        scale = self.scaling(sigma.reshape(-1))
        return self.beta.exp(), scale[:, :, None, None, None]

    def energy(self, x: torch.Tensor, sigma) -> torch.Tensor:
        """One value per item of ``x``, real ``(n, channels, z, y, x)``."""
        return self._run(x, sigma, True, False)[0]

    def gradient(self, x: torch.Tensor, sigma) -> torch.Tensor:
        return self._run(x, sigma, False, True)[1]

    def both(self, x: torch.Tensor, sigma, inside: slice = _ALL):
        """Energy and gradient.  The energy counts only planes ``inside`` along z."""
        return self._run(x, sigma, True, True, inside)

    def _run(self, x, sigma, energy: bool, gradient: bool, inside=_ALL):
        beta, scale = self._levels(x, sigma)
        weak, total, slope = self.weak_convexity, 0.0, 0.0
        turns = len(_TURNS) if self.rotations else 1
        if self._compiled(x):
            return self._run_compiled(x, beta, scale, energy, gradient, inside)
        for weights in self._oriented():
            g = self._forth(x, weights) * scale
            if energy:
                seen = g[:, :, inside]
                r = (_huber(beta * seen) / beta - weak * _huber(seen)) / scale**2
                total = total + r.sum((1, 2, 3, 4), dtype=torch.float64) / turns
                del seen, r
            if gradient:
                g = ((beta * g).clamp(-1, 1) - weak * g.clamp(-1, 1)) / scale
                slope = slope + self._back(g, weights) / turns
        return total, slope

    # --- on a card, with nothing recorded ----------------------------------------

    def _compiled(self, x) -> bool:
        if not x.is_cuda or x.dtype != torch.float32 or self._pad != 1:
            return False
        held = (x, *self.parameters())
        if torch.is_grad_enabled() and any(t.requires_grad for t in held):
            return False
        pairs = [(f.in_channels, f.out_channels) for f in self.filters]
        return (
            pairs == [(2, 4), (4, 8), (8, 16)] and network_library("cuda") is not None
        )

    def _tables(self):
        """The filters of every orientation and their adjoints, as the kernel reads
        them: neighbour, channel in, channel out."""

        def table(w):  # (out, in, z, y, x)
            w = F.pad(w, (0,) * 9 + (-w.shape[0] % 4,))
            return w.permute(2, 3, 4, 1, 0).contiguous()

        key = [(id(p), p._version, p.data_ptr()) for p in self.parameters()]
        if self._made is None or self._made[0] != key:
            tables = []
            for weights in self._oriented():
                back = [w.transpose(0, 1).flip(2, 3, 4) for w in reversed(weights)]
                tables.append([table(w) for w in (*weights, *back)])
            self._made = key, tables
        return self._made[1]

    def __getstate__(self):  # a copy has its own
        return {**self.__dict__, "_made": None}

    def _run_compiled(self, x, beta, scale, energy, gradient, inside):
        sizes = [2, 4, 8, 16, 8, 4, 2]
        n, _, *extent = x.shape
        run = network_library("cuda").mrlang_cuda_filter3
        weak = torch.tensor([self.weak_convexity], device=x.device)
        tables = self._tables()
        share = 1.0 / len(tables)
        total = x.new_zeros(n, dtype=torch.float64) if energy else 0.0
        slope = torch.empty_like(x) if gradient else 0.0
        steps = 6 if gradient else 3
        with _stream(x.device) as stream:
            for k in range(n):
                settings = torch.cat(
                    [beta[None], weak, scale[k % len(scale)].flatten()]
                )
                first = x[k].movedim(0, -1).contiguous()
                values = x.new_empty(extent) if energy else None
                out = x.new_empty(*extent, 2) if gradient else None
                for turn, filters in enumerate(tables):
                    a = first
                    for i in range(steps):
                        shape = (ctypes.c_int64 * 5)(sizes[i], sizes[i + 1], *extent)
                        middle, last = i == 2, i == 5
                        b = out if last else None
                        if b is None and (gradient or not middle):
                            b = x.new_empty(*extent, sizes[i + 1])
                        _check(
                            run(
                                a.data_ptr(),
                                None if b is None else b.data_ptr(),
                                filters[i].data_ptr(),
                                shape,
                                settings.data_ptr() if middle else None,
                                values.data_ptr() if middle and energy else None,
                                share if middle or last else 1.0,
                                int(turn > 0 and (middle or last)),
                                stream,
                            )
                        )
                        a = b
                    del a, b
                if energy:
                    total[k] = values[inside].sum(dtype=torch.float64)
                if gradient:
                    slope[k] = out.movedim(-1, 0)
        return total, slope

    def slab_bytes(self, area: int) -> int:
        """About what one plane of ``area`` voxels takes on the card."""
        last = self.filters[-1].out_channels
        if self._compiled(self.beta.detach().new_empty(0)):
            return 4 * area * 34
        return 4 * area * (4 * last + 8 * self.filters[0].in_channels)

    def extra_repr(self) -> str:
        count = sum(math.prod(p.shape) for p in self.parameters())
        return f"{count} parameters, rotations={self.rotations}"
