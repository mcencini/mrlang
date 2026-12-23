"""WCRR: a learned regularizer with its energy and gradient, for 3-D complex images.

From https://github.com/Shamachrist7/wcrr-noncartesian-3d-mri
(``reg_architecture/wcrr.py``, MIT; Wache et al., Magn Reson Med,
doi:10.1002/mrm.70632), with its parameter names and its weights.  Different here:

- filters are rotated, not the image, so nothing the size of the volume is copied;
- unless derivatives are recorded, a few planes are in memory at a time, as every
  filter needs only a plane above and one below: nothing is computed twice;
- there, a kernel for so few channels takes the place of PyTorch's convolutions
  (runtime/potential.h);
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

from ._autograd import recorded
from ._networks import _check, _stream
from ._runtime import network_library

__all__ = ["WCRR"]

#: Voxels that go through together: enough for launches not to matter on a card.
_TOGETHER = 1 << 18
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

    def both(self, x: torch.Tensor, sigma):
        return self._run(x, sigma, True, True)

    def _run(self, x, sigma, energy: bool, gradient: bool):
        if not recorded(x, sigma, *self.parameters()):
            return self._rolled(x, sigma, energy, gradient)
        beta, scale = self._levels(x, sigma)
        total, slope = 0.0, 0.0
        turns = len(_TURNS) if self.rotations else 1
        for weights in self._oriented():
            r, g = self._potential(self._forth(x, weights), beta, scale, energy)
            if energy:
                total = total + r.sum((1, 2, 3, 4), dtype=torch.float64) / turns
            if gradient:
                slope = slope + self._back(g, weights) / turns
        return total, slope

    def _potential(self, g, beta, scale, energy: bool = True):
        """Of filtered images: their energy, and what the adjoint filters are given."""
        weak = self.weak_convexity
        g = g * scale
        r = None
        if energy:
            r = (_huber(beta * g) / beta - weak * _huber(g)) / scale**2
        return r, ((beta * g).clamp(-1, 1) - weak * g.clamp(-1, 1)) / scale

    # --- a few planes at a time, with nothing recorded -------------------------------

    def planes(self, area: int, budget: int | None = None) -> int:
        """How many planes of ``area`` voxels go through together, by default or in
        ``budget`` bytes where that is less."""
        count = min(max(-(-_TOGETHER // area), 2), 32)
        if budget is not None:
            widths = [f.in_channels for f in self.filters]
            widths += [f.out_channels for f in reversed(self.filters)]
            turns = len(_TURNS) if self.rotations else 1
            kept = turns * 2 * self._pad * sum(widths)
            a_plane = max(a + b for a, b in zip(widths, widths[1:], strict=False))
            a_plane += 2 * widths[0] + 1  # the image, the gradient, the energy
            count = min(count, int(budget / (4 * area) - kept) // a_plane)
        return max(count, 1)

    def roll(self, sigma, plane: tuple[int, int], device, energy=True, gradient=True):
        """Takes one real image ``(channels, z, y, x)`` in parts along z: ``push(part,
        last)`` returns the energy, and the gradient of planes that follow those it
        returned before."""
        return _Rolling(self, sigma, plane, device, energy, gradient)

    def _rolled(self, x, sigma, energy: bool, gradient: bool):
        n, _, depth, *plane = x.shape
        total = x.new_zeros(n, dtype=torch.float64) if energy else 0.0
        slope = torch.empty_like(x) if gradient else 0.0
        sigma = torch.as_tensor(sigma, dtype=torch.float32).reshape(-1)
        step = self.planes(math.prod(plane))
        with torch.no_grad():
            for k in range(n):
                roll = self.roll(sigma[k % len(sigma)], plane, x.device, energy, gradient)  # fmt: skip # noqa: E501
                at = 0
                for start in range(0, depth, step):
                    part = x[k, :, start : start + step]
                    value, g = roll.push(part, start + step >= depth)
                    if energy:
                        total[k] += value
                    if g is not None:
                        slope[k, :, at : at + g.shape[1]] = g
                        at += g.shape[1]
        return total, slope

    def _compiled(self, x) -> bool:
        """Whether the kernels of runtime/potential.h do it."""
        pairs = [(f.in_channels, f.out_channels) for f in self.filters]
        return (
            x.device.type in ("cpu", "cuda")
            and self._pad == 1
            and pairs == [(2, 4), (4, 8), (8, 16)]
            and network_library(x.device.type) is not None
        )

    def _tables(self, compiled: bool):
        """The filters of every orientation, then their adjoints; for the kernel as it
        reads them: neighbour, channel in, channel out."""

        def table(w):  # (out, in, z, y, x)
            if not compiled:
                return w.contiguous()
            w = F.pad(w, (0,) * 9 + (-w.shape[0] % 4,))
            return w.permute(2, 3, 4, 1, 0).contiguous()

        key = [(id(p), p._version, p.data_ptr()) for p in self.parameters()]
        key.append(compiled)
        if self._made is None or self._made[0] != key:
            tables = []
            for weights in self._oriented():
                back = [w.transpose(0, 1).flip(2, 3, 4) for w in reversed(weights)]
                tables.append([table(w) for w in (*weights, *back)])
            self._made = key, tables
        return self._made[1]

    def __getstate__(self):  # a copy has its own
        return {**self.__dict__, "_made": None}

    def extra_repr(self) -> str:
        count = sum(math.prod(p.shape) for p in self.parameters())
        return f"{count} parameters, rotations={self.rotations}"


class _Rolling:
    """One image through the filters and their adjoints, part after part along z.

    Before every filter wait the last planes it was given: those the next planes need
    as neighbours.  At both ends of the volume they are zeros.
    """

    def __init__(self, net: WCRR, sigma, plane, device, energy, gradient) -> None:
        self.net, self.plane = net, tuple(plane)
        self.energy, self.gradient = energy, gradient
        like = net.beta.detach().new_empty(0, device=device)
        self.compiled = net._compiled(like)
        self.tables = net._tables(self.compiled)
        self.beta, self.scale = net._levels(like, sigma)
        weak = like.new_tensor([net.weak_convexity])
        self.settings = torch.cat([self.beta[None], weak, self.scale.flatten()])
        self.half = len(net.filters)
        self.widths = [f.in_channels for f in net.filters]
        self.widths += [f.out_channels for f in reversed(net.filters)]
        self.widths.append(self.widths[0])
        self.device = device
        self.first = self._empty(0, net._pad).zero_()
        self.waiting = [
            [self._empty(i, net._pad).zero_() for i in range(1, self._steps())]
            for _ in self.tables
        ]

    def _steps(self) -> int:
        return (2 if self.gradient else 1) * self.half

    def _empty(self, step: int, count: int) -> torch.Tensor:
        """``count`` planes as they enter a filter: (z, y, x, channel) for the kernel,
        (channel, z, y, x) for PyTorch."""
        shape, c = (count, *self.plane), self.widths[step]
        shape = (*shape, c) if self.compiled else (c, *shape)
        return torch.empty(shape, device=self.device)

    def _planes(self, a, start: int, count: int):
        return a.narrow(0 if self.compiled else 1, start, count)

    def _count(self, a) -> int:
        return a.shape[0 if self.compiled else 1]

    def _join(self, step: int, before, new: int, last: bool):
        """Room for ``new`` planes behind those that waited; zeros after the last."""
        pad = self.net._pad if last else 0
        held = self._count(before)
        a = self._empty(step, held + new + pad)
        self._planes(a, 0, held).copy_(before)
        if pad:
            self._planes(a, held + new, pad).zero_()
        return a, self._planes(a, held, new)

    def _rest(self, a):
        """The planes the next part needs again."""
        keep = min(2 * self.net._pad, self._count(a))
        return self._planes(a, self._count(a) - keep, keep).clone()

    def push(self, part: torch.Tensor, last: bool):
        a, into = self._join(0, self.first, part.shape[1], last)
        into.copy_(part.movedim(0, -1) if self.compiled else part)
        self.first = None if last else self._rest(a)
        room: dict = {}  # what the orientations add up in
        for turn, filters in enumerate(self.tables):
            b = a
            for i in range(self._steps()):
                new = max(self._count(b) - 2 * self.net._pad, 0)
                if i + 1 < self._steps():
                    waited = self.waiting[turn][i]
                    c, into = self._join(i + 1, waited, new, last)
                else:
                    c = into = self._sum(room, "slope", new) if self.gradient else None
                if new:
                    self._filter(i, filters[i], b, into, new, turn, room)
                if i + 1 < self._steps():
                    self.waiting[turn][i] = None if last else self._rest(c)
                b = c
        value = room["energy"].sum(dtype=torch.float64) if "energy" in room else 0.0
        g = room.get("slope")
        if g is not None and self.compiled:
            g = g.movedim(-1, 0)
        return value, g

    def _sum(self, room, name: str, count: int):
        if name not in room:
            a = self._empty(0, count)
            room[name] = a if name == "slope" else a.new_empty(count, *self.plane)
        return room[name]

    def _filter(self, i: int, weights, a, into, new: int, turn: int, room) -> None:
        """Filter ``i`` for ``new`` planes; ``a`` has the neighbours of the outer ones
        too.  The orientations are averaged where they are added up."""
        middle, final = i == self.half - 1, i == 2 * self.half - 1
        values = self._sum(room, "energy", new) if middle and self.energy else None
        share = 1.0 / len(self.tables)
        if self.compiled:
            shape = (ctypes.c_int64 * 5)(
                self.widths[i], self.widths[i + 1], new, *self.plane
            )
            kind = a.device.type
            call = (
                a.data_ptr(),
                None if into is None else into.data_ptr(),
                weights.data_ptr(),
                shape,
                self.settings.data_ptr() if middle else None,
                None if values is None else values.data_ptr(),
                share if middle or final else 1.0,
                int(turn > 0 and (middle or final)),
            )
            run = getattr(network_library(kind), f"mrlang_{kind}_filter3")
            if kind == "cpu":
                run(*call, torch.get_num_threads())
            else:
                with _stream(a.device) as stream:
                    _check(run(*call, stream))
            return
        pad = self.net._pad
        b = F.conv3d(a[None], weights, padding=(0, pad, pad))
        if middle:
            r, b = self.net._potential(b, self.beta, self.scale, self.energy)
            if values is not None:
                r = r[0].sum(0).mul_(share)
                values.copy_(r) if turn == 0 else values.add_(r)
        if into is not None:
            if final and turn:
                into.add_(b[0], alpha=share)
            else:
                into.copy_(b[0].mul_(share) if final else b[0])
