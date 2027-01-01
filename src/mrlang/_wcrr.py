"""WCRR: a learned regularizer with its energy and gradient, for 3-D complex images.

From https://github.com/Shamachrist7/wcrr-noncartesian-3d-mri
(``reg_architecture/wcrr.py``, MIT; Wache et al., Magn Reson Med,
doi:10.1002/mrm.70632), with its parameter names and its weights.  Different here:

- filters are rotated, not the image, so nothing the size of the volume is copied;
- a few planes are in memory at a time, as every filter needs only a plane above and
  one below: nothing is computed twice;
- so are they for the derivatives, of the image, the noise level and the weights
  (``_Pull``): only the image is kept for them;
- there, a kernel for so few channels takes the place of PyTorch's convolutions
  (runtime/potential.h);
- the energy is divided by the four orientations, as the gradient is (the original
  leaves that out where it returns both at once).
"""

from __future__ import annotations

import copy
import ctypes
import itertools
import math
import pathlib
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch import nn

from . import _autograd
from . import _stream as _memory
from ._autograd import Once, recorded
from ._call import extension
from ._networks import _check, _stream
from ._runtime import network_library

__all__ = ["WCRR"]

#: Rows of partial sums for the gradients of the weights, and for those of the levels.
#: On a card the first are blocks and the second threads, 128 to a block.
_ROWS = {"cpu": (64, 64), "cuda": (1024, 1 << 15)}
#: Bytes left for the planes on their way, beside what ``_Curved`` keeps.
_PASSING = 1 << 28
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
        self._radius = (kernel // 2) * len(self.filters)  # of the filters together
        self._pad = kernel // 2
        self._made = None
        self._turns, self._order = _TURNS if rotations else _TURNS[:1], (0, 1, 2)

    @classmethod
    def pretrained(cls) -> WCRR:
        """With the weights published with the paper."""
        net = cls()
        file = pathlib.Path(__file__).parent / "_weights" / "wcrr_calgary_campinas.pt"
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        return net.requires_grad_(False)

    def reach(self, shape: Sequence[int]) -> tuple:
        """How many neighbours along each axis a voxel of the gradient depends on, for
        images ``(n, z, y, x)``, or real with channels behind ``n``.  The energy is a
        sum over all of an image."""
        front = (0,) * min(len(shape) - 3, 1) + (None,) * (len(shape) - 4)
        return front + (2 * self._radius,) * 3

    def moved(self, order: Sequence[int]) -> WCRR:
        """This regularizer for volumes whose three axes are in another order, with
        the same parameters: its filters are turned instead of the image."""
        order = tuple(int(a) for a in order)
        if sorted(order) != [0, 1, 2]:
            raise ValueError(f"{order} is no order of three axes")
        other = copy.copy(self)
        other._order = tuple(self._order[a] for a in order)
        other._turns = tuple(
            t if t is None else tuple(order.index(a + 3) - 3 for a in t)
            for t in self._turns
        )
        return other

    def curvature(self) -> tuple[float, float]:
        """Bounds of the energy's second derivative, whatever ``sigma``: the filters
        together do not enlarge an image, and between them is a potential whose
        slope rises by ``beta`` at most and falls by the weak convexity."""
        beta, weak = float(self.beta.detach().exp()), self.weak_convexity
        return -weak, max(beta - weak, 0.0)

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
        extent = 4 * self._radius + 1
        cin = weights[0].shape[1]
        # A point in each channel.  The original puts all of them in one image.
        points = weights[0].new_zeros(1, cin, extent, extent, extent)
        points[0, :, 2 * self._radius, 2 * self._radius, 2 * self._radius] = 1
        answer = self._back(self._forth(points, weights), weights)
        largest = torch.fft.fftn(answer.float()).abs().max()
        weights = [weights[0] / largest.sqrt(), *weights[1:]]
        if self._order == (0, 1, 2):
            return weights
        return [w.permute(0, 1, *(a + 2 for a in self._order)) for w in weights]

    def _oriented(self, weights):
        for turn in self._turns:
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
        return self.by_planes(x, sigma, energy, gradient)

    def by_planes(
        self, x, sigma, energy=True, gradient=True, *, scale=1.0, device=None, into=None
    ):
        """Energies and gradients of images ``x`` (``(n, z, y, x)``, or real with
        channels behind ``n``) in units of ``scale``, a few planes at a time.  No more
        than those are on ``device``; the gradient is where the images are.  What is
        not asked for is zero.  With ``into``, an array and a factor, the gradient is
        added there that many times instead, with nothing recorded.

        Their derivatives keep only ``x``, and go through it in the same way."""
        job = _Job(self, x, sigma, energy, gradient, float(scale), device)
        if into is not None or not recorded(x, sigma, *self.parameters()):
            return job.run(x, into)
        beta, levels = self._levels(self.beta, sigma)
        given = beta, levels, *self._weights()
        if any(fwAD._current_level >= 0 and _moves(v) for v in (x, *given)):
            made = job.whole(x, *given)
        else:
            made = _Kept.apply(job, x, *given)
        return tuple(0.0 if v is None else v for v in made)

    def bending(self, x, sigma, *, scale=1.0, device=None):
        """The second derivative of the energies at ``x``, as a function of the image it
        and an array are given to: it adds a multiple of the result to the array, the
        multiple being the last argument.  ``x`` may be on the host.

        Its first call notes where the potential is curved (``_Curved``), as far as
        there is room to spare; the next ones filter ``x`` only for the rest."""
        job = _Job(self, x, sigma, False, True, float(scale), device).ready()
        with torch.no_grad():
            given = self._levels(self.beta, sigma)
        noted = _Curved(job)
        return lambda direction, *into: job.bent(x, given, direction, into, noted)

    def along(self, x, sigma, direction, *, scale=1.0, device=None):
        """The inner product of the gradient at ``x`` and ``direction``, to be
        differentiated by the noise level and the parameters, not by these images."""
        job = _Job(self, x, sigma, False, True, float(scale), device).ready()
        given = *self._levels(self.beta, sigma), *self._weights()
        return _Along.apply(job, x, direction, *given)

    def _all_at_once(self, x, beta, scale, weights, energy: bool, gradient: bool):
        """With PyTorch's own derivatives, of any order, and everything kept."""
        total, slope = 0.0, 0.0
        turns = len(self._turns)
        for w in self._oriented(weights):
            r, g = self._potential(self._forth(x, w), beta, scale, energy)
            if energy:
                total = total + r.sum((1, 2, 3, 4), dtype=torch.float64) / turns
            if gradient:
                slope = slope + self._back(g, w) / turns
        return total, slope

    def _potential(self, g, beta, scale, energy: bool = True):
        """Of filtered images: their energy, and what the adjoint filters are given."""
        weak = self.weak_convexity
        g = g * scale
        r = None
        if energy:
            r = (_huber(beta * g) / beta - weak * _huber(g)) / scale**2
        return r, ((beta * g).clamp(-1, 1) - weak * g.clamp(-1, 1)) / scale

    # --- a few planes at a time ------------------------------------------------------

    def planes(
        self,
        area: int,
        budget: int | None = None,
        images: int = 1,
        card: bool = False,
        waiting: int | None = None,
    ) -> int:
        """How many planes of ``area`` voxels go through together, by default or in
        ``budget`` bytes where that is less; ``images`` side by side up to the
        middle.  A ``card`` takes more.  ``waiting``: planes that stay for the next, by
        default those of all orientations."""
        widths = [f.in_channels for f in self.filters]
        widths += [f.out_channels for f in reversed(self.filters)]
        if waiting is None:
            waiting = 2 * self._pad * len(self._turns)
        budget = -1 if budget is None else max(budget, 0)
        return extension().planes(area, budget, images, waiting, tuple(widths), card)

    def _compiled(self, x) -> bool:
        """Whether the kernels of runtime/potential.h do it."""
        pairs = [(f.in_channels, f.out_channels) for f in self.filters]
        return (
            x.device.type in ("cpu", "cuda")
            and self._pad == 1
            and pairs == [(2, 4), (4, 8), (8, 16)]
            and x.dtype == torch.float32
            and all(p.dtype == torch.float32 for p in self.parameters())
            and network_library(x.device.type) is not None
        )

    def _tables(self, compiled: bool):
        """The filters of every orientation, then their adjoints; for the kernel as it
        reads them: neighbour, channel in, channel out.  A card's keeps those of the
        first orientation, and turns them itself (``_Placed``)."""

        def table(w):  # (out, in, z, y, x)
            if not compiled:
                return w.contiguous()
            w = F.pad(w, (0,) * 9 + (-w.shape[0] % 4,))
            return w.permute(2, 3, 4, 1, 0).contiguous()

        key = [(id(p), p._version, p.data_ptr()) for p in self.parameters()]
        card = compiled and _on_card(self.beta.device)
        key += [compiled, card]
        if self._made is None or self._made[0] != key:
            tables = []
            for weights in self._oriented(self._weights()):
                back = [w.transpose(0, 1).flip(2, 3, 4) for w in reversed(weights)]
                tables.append([table(w) for w in (*weights, *back)])
                if card:
                    tables = _placed(tables[0], self._turns)
                    break
            self._made = key, tables
        return self._made[1]

    def __getstate__(self):  # a copy has its own
        return {**self.__dict__, "_made": None}

    def extra_repr(self) -> str:
        count = sum(math.prod(p.shape) for p in self.parameters())
        return f"{count} parameters, rotations={self.rotations}"


def _on_card(device) -> bool:
    return device.type == "cuda"


#: Of the filters that a card has in its constant memory.
_VERSIONS = itertools.count(1)


class _Placed(NamedTuple):
    """One filter in one orientation, as runtime/cuda/potential.cuh finds it."""

    all: torch.Tensor  # those of the network, one after the other
    taps: torch.Tensor  # where each of the turns has the 27 neighbours
    at: tuple[int, int, int]  # the filter's first number, the turn, the version


def _placed(tables, turns) -> list[list[_Placed]]:
    taps = torch.arange(27, dtype=torch.int32, device="cpu").view(3, 3, 3)
    taps = [taps if t is None else taps.rot90(-1, t) for t in turns]
    taps = torch.stack((taps * 4)[:4]).contiguous()
    everything = torch.cat([w.flatten() for w in tables])
    begins = [0, *itertools.accumulate(w.numel() for w in tables)]
    version = next(_VERSIONS)
    return [
        [_Placed(everything, taps, (at, turn, version)) for at in begins[:-1]]
        for turn in range(len(turns))
    ]


def _moves(v) -> bool:
    return isinstance(v, torch.Tensor) and fwAD.unpack_dual(v).tangent is not None


class _Filters:
    """The filters of a network and their adjoints, for planes of one size."""

    def __init__(self, net: WCRR, tables, plane, device, compiled: bool) -> None:
        self.net, self.plane, self.device = net, tuple(plane), device
        self.compiled, self.tables = compiled, tables
        self.half = len(net.filters)
        self.widths = [f.in_channels for f in net.filters]
        self.widths += [f.out_channels for f in reversed(net.filters)]
        self.widths.append(self.widths[0])

    def _empty(self, step: int, count: int) -> torch.Tensor:
        """``count`` planes as they enter a filter: (z, y, x, channel) for the kernel,
        (channel, z, y, x) for PyTorch."""
        shape, c = (count, *self.plane), self.widths[step]
        shape = (*shape, c) if self.compiled else (c, *shape)
        return torch.empty(shape, device=self.device, dtype=self.net.beta.dtype)

    def _planes(self, a, start: int, count: int):
        return a.narrow(0 if self.compiled else 1, start, count)

    def _count(self, a) -> int:
        return a.shape[0 if self.compiled else 1]

    def _kernel(self, i, weights, a, into, new, settings=None, values=None, share=1.0, add=False):  # fmt: skip # noqa: E501
        """runtime/potential.h: filter ``i`` for ``new`` planes."""
        shape = self.widths[i], self.widths[i + 1], new, *self.plane
        if isinstance(weights, _Placed):
            shape = (ctypes.c_int64 * 8)(*shape, *weights.at)
            where = weights.all.data_ptr(), shape, weights.taps.data_ptr()
        else:
            where = weights.data_ptr(), (ctypes.c_int64 * 5)(*shape)
        call = (
            a.data_ptr(),
            None if into is None else into.data_ptr(),
            *where,
            None if settings is None else settings.data_ptr(),
            None if values is None else values.data_ptr(),
            share,
            int(add),
        )
        # The orientation table is passed by value on the host. The
        # coefficient bank itself is read by an asynchronous device copy.
        bank = weights.all if isinstance(weights, _Placed) else weights
        self._run("filter3", *call, owners=(a, into, bank, settings, values))

    def _run(self, name: str, *call, owners) -> None:
        kind = self.device.type
        run = getattr(network_library(kind), f"mrlang_{kind}_{name}")
        if kind == "cpu":
            run(*call, torch.get_num_threads())
        else:
            with _stream(self.device, *owners) as stream:
                _check(run(*call, stream))


class _Rolling(_Filters):
    """One image through the filters and their adjoints, part after part along z:
    ``push(part, last)`` returns the energy, and the gradient of planes that follow
    those it returned before.

    Before every filter wait the last planes it was given: those the next planes need
    as neighbours.  At both ends of the volume they are zeros.
    """

    def __init__(self, net: WCRR, sigma, plane, device, energy, gradient) -> None:
        like = net.beta.detach().new_empty(0, device=device)
        compiled = net._compiled(like)
        super().__init__(net, net._tables(compiled), plane, device, compiled)
        self.energy, self.gradient = energy, gradient
        self._start(*net._levels(like, sigma))

    def _start(self, beta, scale) -> None:
        net, self.beta, self.scale = self.net, beta, scale
        weak = beta.new_tensor([net.weak_convexity])
        self.settings = torch.cat([self.beta[None], weak, self.scale.flatten()])
        self.first = self._empty(0, net._pad).zero_()
        self.waiting = self._zeros(self._steps())

    def _zeros(self, steps: int) -> list:
        """What waits before the filters 1 to ``steps`` of every orientation."""
        return [
            [self._empty(i, self.net._pad).zero_() for i in range(1, steps)]
            for _ in self.tables
        ]

    def _steps(self) -> int:
        return (2 if self.gradient else 1) * self.half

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
            self._through(range(self._steps()), a, turn, filters, room, last)
        value = room["energy"].sum(dtype=torch.float64) if "energy" in room else 0.0
        g = room.get("slope")
        if g is not None and self.compiled:
            g = g.movedim(-1, 0)
        return value, g

    def _through(self, steps, b, turn: int, filters, room, last: bool) -> None:
        for i in steps:
            new = max(self._count(b) - 2 * self.net._pad, 0)
            if i + 1 < self._steps():
                c, into = self._join(i + 1, self.waiting[turn][i], new, last)
            else:
                c = into = self._sum(room, "slope", new) if self.gradient else None
            if new:
                self._filter(i, filters[i], b, into, new, turn, room)
            if i + 1 < self._steps():
                self.waiting[turn][i] = None if last else self._rest(c)
            b = c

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
            ends = middle or final
            self._kernel(
                *(i, weights, a, into, new, self.settings if middle else None, values),
                share=share if ends else 1.0,
                add=turn > 0 and ends,
            )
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


class _Curved:
    """Where the potential of each filtered image is curved: all that a second
    derivative needs of the image, 32 bits for the 16 channels of a voxel.  Noted are
    as many orientations as fit half of what is to spare, at 256^3 of 64 MiB each and an
    image: for those the image itself is not filtered again."""

    def __init__(self, job: _Job) -> None:
        self.job, self.known = job, False  # not before a pass over all images
        self.turns: list | None = None

    def ready(self) -> _Curved:
        job = self.job
        if self.turns is None:
            shape = job.count, job.depth, *job.plane
            room = _memory.spare(job.device) - _PASSING if job.compiled else 0
            count = min(max(room // (8 * math.prod(shape)), 0), len(job.tables))
            made = (torch.empty(shape, dtype=torch.int32, device=job.device) for _ in range(count))  # fmt: skip # noqa: E501
            self.turns = [*made]
        return self


class _Bent(_Rolling):
    """The second derivative of the energy at an image, applied to a ``direction``:
    ``W^T (phi'(W x) W direction)``, both images through the filters side by side.  It
    is what a linear solve with that derivative asks for, step after step, and no
    plane is filtered twice, as those at the ends of a part are in ``_Pull``."""

    def __init__(self, job: _Job, beta, scale, noted: Sequence, known: bool) -> None:
        _Filters.__init__(
            self, job.net, job.tables, job.plane, job.device, job.compiled
        )
        self.energy, self.gradient = False, True
        self._start(beta.detach(), scale.detach())
        self.also = self.first.clone()
        self.beside = self._zeros(self.half)
        # Of the first orientations, and whether it is written there already.
        self.noted, self.known, self.done = noted, known, 0

    def push(self, part, direction, last: bool):
        """``part`` may be None if all orientations are known."""
        both = [None, None]
        for k, planes in enumerate((part, direction)):
            if planes is not None:
                held = self.also if k else self.first
                both[k], into = self._join(0, held, planes.shape[1], last)
                into.copy_(planes.movedim(0, -1) if self.compiled else planes)
        rest = (None if last or a is None else self._rest(a) for a in both)
        self.first, self.also = rest
        room: dict = {}
        for turn, filters in enumerate(self.tables):
            curved = self.noted[turn] if turn < len(self.noted) else None
            known = self.known and curved is not None
            waiting, beside = self.waiting[turn], self.beside[turn]
            a, d = both
            for i in range(self.half):
                new, final = max(self._count(d) - 2 * self.net._pad, 0), i + 1 == self.half  # fmt: skip # noqa: E501
                b = u = None
                if not known:
                    b, u = self._join(i + 1, waiting[i], new, last)
                if known or not final:
                    held = waiting if final else beside
                    e, v = self._join(i + 1, held[i], new, last)
                else:
                    e = v = self._empty(i + 1, new)
                if new:
                    if not known:
                        self._plain(i, filters[i], a, u, new)
                    self._plain(i, filters[i], d, v, new)
                    if final:
                        at = None if curved is None else curved[self.done :]
                        self._bend(u, v, at)
                if not known:
                    waiting[i] = None if last else self._rest(b)
                if known or not final:
                    held[i] = None if last else self._rest(e)
                a, d = b, e
            if known:
                a = d
            del b, u, d, e, v
            adjoint = range(self.half, 2 * self.half)
            self._through(adjoint, a, turn, filters, room, last)
        self.done += new
        g = room["slope"]
        return g.movedim(-1, 0) if self.compiled else g

    def _plain(self, i: int, weights, a, into, new: int) -> None:
        if self.compiled:
            self._kernel(i, weights, a, into, new)
        else:
            pad = self.net._pad
            into.copy_(F.conv3d(a[None], weights, padding=(0, pad, pad))[0])

    def _bend(self, u, v, curved) -> None:
        """``u`` becomes ``phi'(u) v``; ``v`` does where there is no ``u``, but
        ``curved`` was written for it before."""
        if self.compiled:
            at = (None if t is None else t.data_ptr() for t in (u, v, curved))
            count = math.prod(v.shape[:3])
            self._run(
                "turn_on",
                *at,
                count,
                self.settings.data_ptr(),
                owners=(u, v, curved, self.settings),
            )
        else:
            scale = self.scale.flatten()[:, None, None, None]
            steep, near = _bends(u * scale, self.beta)
            u.copy_(v * (self.beta * steep - self.net.weak_convexity * near))


# --- derivatives ---------------------------------------------------------------------


def _bends(t, beta):
    """Where the two parts of the potential are not yet linear, as numbers."""
    return ((beta * t).abs() < 1).float(), (t.abs() < 1).float()


class _Planes:
    """Planes of a volume that wait for others: ``a`` begins with plane ``start``.
    Those before the volume and behind it are zeros."""

    # Not the filters themselves, which hold these: a cycle would keep every array
    # until Python looks for cycles.
    def __init__(self, filters: _Filters, step: int) -> None:
        self.pad, self.axis = filters.net._pad, 0 if filters.compiled else 1
        self.a, self.start = filters._empty(step, self.pad).zero_(), -self.pad

    @property
    def stop(self) -> int:
        return self.start + self.a.shape[self.axis]

    def of(self, start: int, stop: int):
        return self.a.narrow(self.axis, start - self.start, stop - start)

    def more(self, count: int, last: bool, first: int):
        """Room for ``count`` new planes, returned to be written into; those before
        ``first`` are not needed any more."""
        first = min(max(first, self.start), self.stop)
        held, kept, shape = self.of(first, self.stop), self.stop - first, [*self.a.shape]  # fmt: skip # noqa: E501
        shape[self.axis] = kept + count + self.pad * last
        a = self.a.new_empty(shape)
        a.narrow(self.axis, 0, kept).copy_(held)
        if last:
            a.narrow(self.axis, kept + count, self.pad).zero_()
        self.a, self.start = a, first
        return a.narrow(self.axis, kept, count)


class _Pull(_Filters):
    """The derivatives of ``energy * E(x) + sum(cotangent * gradient of E(x))``, part
    after part along z, as ``_Rolling`` goes.

    With ``u = W x`` and ``v = W cotangent``, that is a sum over the voxels of
    ``energy * e(u) + phi(u) v``, as the gradient is ``W^T phi(W x)``.  So the adjoint
    filters do the rest: neither the gradient nor anything of the size of the volume
    is made again, and no plane is filtered twice.  What entered a filter waits until
    the derivative by what left it is there, a few planes later.  One orientation goes
    through the volume after another, so that little waits at a time: ``begin`` it.
    """

    def __init__(self, job, tables, plane, given, needs) -> None:
        super().__init__(job.net, tables, plane, job.device, job.compiled)
        beta, self.scales, *weights = given
        self.beta, self.job = float(beta), job
        self.of_x, self.of_beta, self.of_scale, *of_weights = needs
        self.of_weights = any(of_weights)
        self.d_beta = torch.zeros((), dtype=torch.float64, device=self.device)
        self.value = torch.zeros_like(self.d_beta)  # of <gradient, cotangent>
        self.d_scale = torch.zeros_like(self.scales, dtype=torch.float64)
        self.d_weights = [torch.zeros_like(w) for w in weights]
        if self.compiled:
            weak = beta.new_tensor([self.net.weak_convexity])
            self.settings = torch.cat(
                [beta.detach()[None], weak, self.scales.flatten()]
            )
            of_weights, of_levels = _ROWS[self.device.type]
            self.levels = beta.new_zeros(of_levels, 2 + self.scales.numel())
            self.sums = [w.new_zeros(of_weights, w.numel()) for w in weights] if self.of_weights else []  # fmt: skip # noqa: E501
            taps = torch.arange(27, dtype=torch.int32, device="cpu").view(3, 3, 3)
            self.turned = [
                (taps if t is None else taps.rot90(-1, t)).contiguous()
                for t in self.net._turns
            ]

    def finish(self) -> None:
        """Adds up what the kernels left in rows."""
        if self.compiled:
            sums = self.levels.sum(0, dtype=torch.float64)
            self.d_beta += sums[0]
            self.d_scale += sums[1:-1].view_as(self.d_scale)
            self.value += sums[-1]
            for total, rows in zip(
                self.d_weights, self.sums, strict=False
            ):  # none: not asked for
                cout, cin, *extent = total.shape
                total += rows.sum(0).view(*extent, cin, cout).permute(4, 3, 0, 1, 2)

    def begin(self) -> None:
        """Nothing waits yet."""
        there, back = range(self.half), range(self.half, 2 * self.half)
        steps = {"x": there, "c": there, "by u": back, "by v": back}
        self.waiting = None  # what the last orientation left, before there is more
        self.waiting = {
            name: [_Planes(self, i) for i in some] for name, some in steps.items()
        }

    def _new(self, i: int, weights, rows: _Planes, first: int, into) -> None:
        """Filter ``i`` for as many planes as ``into`` has, from ``first`` on."""
        count, pad = self._count(into), self.net._pad
        if not count:
            return
        a = rows.of(first - pad, first + count + pad)
        if self.compiled:
            self._kernel(i, weights, a, into, count)
        else:
            into.copy_(F.conv3d(a[None], weights, padding=(0, pad, pad))[0])

    def _forth(self, turn: int, name: str, part, last: bool):
        """New planes of an image: those that leave the last filter for them."""
        rows, pad, made = self.waiting[name], self.net._pad, None
        for i, row in enumerate(rows):
            done = max(row.stop - pad, 0)  # planes that left this filter before
            # Of a weight's derivative wait the last planes, and their neighbours.
            wait = 2 * pad * (self.half - 1 - i) if self.of_weights else 0
            count = self._count(part)
            row.more(count, last, done - wait - pad).copy_(part)
            new = max(row.stop - pad - done, 0)
            part = made = self._empty(i + 1, new)
            self._new(i, self.tables[turn][i], row, done, made)
        return made

    def _back(self, turn: int, name: str, entered: str, d, last: bool, whole: bool):
        """New planes through the adjoint filters, to those of the image if it is
        ``whole``; the gradients of the weights are taken on the way."""
        pad, rows = self.net._pad, self.waiting[name]
        for i in reversed(range(self.half)):
            row = rows[self.half - 1 - i]
            first = row.stop
            count = self._count(d)
            if self.of_weights and count:
                there = self.waiting[entered][i]
                a = there.of(first - pad, first + count + pad)
                self._correlate(turn, i, a, d)
            if not i and not whole:
                row.start += count  # counted, not kept
                return None
            done = max(first - pad, 0)
            row.more(count, last, done - pad).copy_(d)
            j = 2 * self.half - 1 - i
            d = self._empty(j + 1, max(row.stop - pad - done, 0))
            self._new(j, self.tables[turn][j], row, done, d)
        return d

    def _correlate(self, turn: int, i: int, a, d) -> None:
        """Adds the gradient of the weights of filter ``i``, turned back."""
        pad, total = self.net._pad, self.d_weights[i]
        if self.compiled:
            rows = self.sums[i]
            shape = (ctypes.c_int64 * 5)(*self.widths[i : i + 2], *d.shape[:3])
            turned = self.turned[turn].data_ptr()
            self._run(
                "weights3",
                a.data_ptr(),
                d.data_ptr(),
                shape,
                turned,
                rows.data_ptr(),
                len(rows),
                owners=(a, d, rows),
            )
            return
        g = torch.nn.grad.conv3d_weight(a[None], total.shape, d[None], padding=(0, pad, pad))  # fmt: skip # noqa: E501
        axes = self.net._turns[turn]
        total += g if axes is None else g.rot90(1, axes)

    def push(self, turn: int, x, cotangent, energy: float, last: bool):
        """The next planes of ``x`` and ``cotangent`` for orientation ``turn``: its
        part of the derivative by ``x`` at planes that follow those returned before,
        if it is asked for."""
        if self.compiled:
            x = x.movedim(0, -1)
            cotangent = None if cotangent is None else cotangent.movedim(0, -1)
        u, v, made = self._forth(turn, "x", x, last), None, None
        if cotangent is not None:
            v = self._forth(turn, "c", cotangent, last)
        du = phi = u
        if self._count(u):
            du, phi = self._middle(u, v, energy)
        if self.of_x or self.of_weights:
            made = self._back(turn, "by u", "x", du, last, self.of_x)
        if self.of_weights and cotangent is not None:
            phi = v if phi is u else phi
            self._back(turn, "by v", "c", phi, last, False)
        if made is not None and self.compiled:
            made = made.movedim(-1, 0)
        return made

    def _middle(self, u, v, energy: float):
        """The derivatives with respect to ``u`` and, ``phi(u)``, to ``v``; those of
        ``beta`` and the scales are added up.  Averaged over the orientations."""
        share, weak, beta = 1.0 / len(self.tables), self.net.weak_convexity, self.beta
        if self.compiled:  # in place
            count, rows = math.prod(u.shape[:3]), self.levels
            at = None if v is None else v.data_ptr()
            self._run(
                "bend_and_sum",
                u.data_ptr(),
                at,
                count,
                self.settings.data_ptr(),
                energy,
                share,
                rows.data_ptr(),
                len(rows),
                owners=(u, v, self.settings, rows),
            )
            return u, v
        s = self.scales.flatten()[:, None, None, None]
        axes = (1, 2, 3)
        t = u * s
        steep, near = _bends(t, beta)
        phi = ((beta * t).clamp(-1, 1) - weak * t.clamp(-1, 1)) / s
        if v is not None:
            self.value += share * (phi * v).sum(dtype=torch.float64)
        du = torch.zeros_like(u) if v is None else v * (beta * steep - weak * near)  # fmt: skip # noqa: E501
        if self.of_scale:
            each = du * u
            if v is not None:
                each -= v * phi
            if energy:
                e = (_huber(beta * t) / beta - weak * _huber(t)) / (s * s)
                each += energy * (phi * u - 2 * e)
            each = (each / s).sum(axes, dtype=torch.float64)
            self.d_scale += share * each.view_as(self.d_scale)
        if self.of_beta:
            each = 0.0 if v is None else v * t * steep / s
            if energy:
                bt = beta * t
                each = each + energy * (bt.clamp(-1, 1) * bt - _huber(bt)) / (beta * s) ** 2  # fmt: skip # noqa: E501
            self.d_beta += share * each.sum(dtype=torch.float64)
        if energy:
            du += energy * phi
        return du.mul_(share), phi.mul_(share)


class _Job:
    """One call of ``WCRR.by_planes``."""

    def __init__(self, net: WCRR, x, sigma, energy, gradient, scale, device) -> None:
        self.net, self.energy, self.gradient, self.scale = net, energy, gradient, scale
        self.device = x.device if device is None else torch.device(device)
        self.sigma = torch.as_tensor(sigma, dtype=torch.float32).detach().reshape(-1)
        self.channels = x.dim() == 5
        self.plane = tuple(x.shape[-2:])
        self.depth, self.count = x.shape[-3], x.shape[0]
        self.compiled = self.tables = None

    def ready(self) -> _Job:
        """With the filters, for derivatives alone; ``run`` makes them otherwise."""
        self.compiled = self.net._compiled(self.net.beta)
        self.tables = self.net._tables(self.compiled)
        return self

    def _enter(self, image, start: int, stop: int, scale: float):
        """Planes of an image on the device, channels in front."""
        if self.channels:
            part = image[:, start:stop].to(self.device)
        else:
            part = image[start:stop].to(self.device)
            if part.is_complex():
                part = torch.view_as_real(part.resolve_conj()).movedim(-1, 0)
            else:
                part = part[None]
        return part / scale

    def _leave(self, image, planes, scale: float):
        """``planes`` as those of ``image`` are."""
        planes = planes * scale
        if self.channels:
            return planes.to(image.device)
        if image.is_complex():
            return torch.complex(planes[0], planes[1]).to(image.device)
        return planes[0].to(image.device)

    def _of(self, image, start: int, count: int):
        return image.narrow(1 if self.channels else 0, start, count)

    def _step(self, images: int = 1, waiting: int | None = None) -> int:
        room = _memory.budget(self.device)
        card = self.device.type == "cuda"
        return self.net.planes(math.prod(self.plane), room, images, card, waiting)

    def run(self, x, into=None):
        """Energies and gradients, with nothing recorded; ``into`` as ``by_planes``."""
        net, step, depth = self.net, self._step(), self.depth
        total, slope = 0.0, 0.0
        if self.energy:
            total = torch.zeros(self.count, dtype=torch.float64, device=self.device)
        if self.gradient and into is None:
            slope = torch.empty_like(x, memory_format=torch.contiguous_format)
        with torch.no_grad():
            for k in range(self.count):
                sigma = self.sigma[k % len(self.sigma)]
                roll = _Rolling(net, sigma, self.plane, self.device, self.energy, self.gradient)  # fmt: skip # noqa: E501
                self.compiled, self.tables = roll.compiled, roll.tables
                at = 0
                for start in range(0, depth, step):
                    part = self._enter(x[k], start, min(start + step, depth), self.scale)  # fmt: skip # noqa: E501
                    value, g = roll.push(part, start + step >= depth)
                    if self.energy:
                        total[k] += value
                    if g is not None and g.shape[1]:
                        part = self._leave(x, g, self.scale)
                        if into is None:
                            self._of(slope[k], at, g.shape[1]).copy_(part)
                        else:
                            there = self._of(into[0][k], at, g.shape[1])
                            there.add_(part, alpha=into[1])
                        at += g.shape[1]
        return total, slope

    def whole(self, x, beta, scales, *weights):
        """The same, all at once, as PyTorch records it."""
        near = x.to(self.device)
        if not self.channels:
            near = torch.stack([near.real, near.imag], 1) if near.is_complex() else near[:, None]  # fmt: skip # noqa: E501
        total, g = self.net._all_at_once(near / self.scale, beta, scales, weights, self.energy, self.gradient)  # fmt: skip # noqa: E501
        if self.gradient:
            g = g * self.scale
            if not self.channels:
                g = torch.complex(g[:, 0], g[:, 1]) if x.is_complex() else g[:, 0]
            g = g.to(x.device)
        return (total if self.energy else None), (g if self.gradient else None)

    def bent(self, x, given, direction, into=None, curved: _Curved | None = None):
        """The second derivative of the energies at ``x``, times ``direction``; ``into``
        as ``by_planes``.  ``curved`` is for calls with the same ``x``."""
        beta, scales, depth = *given[:2], self.depth
        noted, known = (curved.ready().turns, curved.known) if curved else ([], False)
        alone = known and len(noted) == len(self.tables)  # without ``x``
        step = self._step(1 if alone else 2)
        out = torch.empty_like(direction) if into is None else into[0]
        with torch.no_grad():
            for k in range(self.count):
                levels = beta, scales[k % len(scales)]
                roll = _Bent(self, *levels, [t[k] for t in noted], known)
                at = 0
                for start in range(0, depth, step):
                    stop = min(start + step, depth)
                    part = None if alone else self._enter(x[k], start, stop, self.scale)  # fmt: skip # noqa: E501
                    along = self._enter(direction[k], start, stop, 1.0)
                    g = roll.push(part, along, stop == depth)
                    if g.shape[1]:
                        there = self._of(out[k], at, g.shape[1])
                        part = self._leave(direction, g, 1.0)
                        if into is None:
                            there.copy_(part)
                        else:
                            there.add_(part, alpha=into[1])
                        at += g.shape[1]
        if curved:
            curved.known = True
        return out

    def pull(self, x, given, d_total, d_slope, needs):
        """The derivatives of ``x`` and of what else was given, for the cotangents of
        energies and gradients."""
        if d_total is None and needs[0] and not any(needs[1:]):
            return self.bent(x, given, d_slope), *(None for _ in given)
        return self._weights(x, given, d_total, d_slope, needs)

    def _weights(self, x, given, d_total, d_slope, needs):
        beta, scales, *weights = given
        dx = torch.zeros_like(x) if needs[0] else None
        d_scales = torch.zeros_like(scales) if needs[2] else None
        d_beta, d_weights = 0.0, None
        # Two images there and two back, of which three planes wait on the average.
        depth, step, self.value = self.depth, self._step(4, 3), 0.0
        for k in range(self.count):
            row = k % len(scales)
            some = beta, scales[row], *weights
            pull = _Pull(self, self.tables, self.plane, some, needs)
            weight = 0.0 if d_total is None else float(d_total[k])
            for turn in range(len(self.tables)):
                pull.begin()
                at = 0
                for a in range(0, depth, step):
                    b = min(a + step, depth)
                    part = self._enter(x[k], a, b, self.scale)
                    g = None
                    if d_slope is not None:  # scale * gradient(x / scale)
                        g = self._enter(d_slope[k], a, b, 1.0 / self.scale)
                    part = pull.push(turn, part, g, weight, b == depth)
                    if part is not None and part.shape[1]:
                        there = self._of(dx[k], at, part.shape[1])
                        there.add_(self._leave(x, part, 1.0 / self.scale))
                        at += part.shape[1]
            pull.finish()
            self.value = self.value + pull.value
            d_beta = d_beta + pull.d_beta
            if needs[2]:
                d_scales[row] += pull.d_scale
            if d_weights is None:
                d_weights = pull.d_weights
            else:
                d_weights = [p + q for p, q in zip(d_weights, pull.d_weights, strict=True)]  # fmt: skip # noqa: E501
        d_beta = d_beta.to(beta.dtype) if needs[1] else None
        d_weights = [d if n else None for d, n in zip(d_weights, needs[3:], strict=True)]  # fmt: skip # noqa: E501
        return dx, d_beta, d_scales, *d_weights


class _Along(Once):
    """``WCRR.along`` as a function of the levels and the filters, whose gradients come
    with the value: they are made of the same filtered images."""

    @staticmethod
    def forward(ctx, job: _Job, x, direction, *given):
        needs = False, *ctx.needs_input_grad[3:]
        _, *made = job.pull(x, given, None, direction, needs)
        ctx.save_for_backward(*made)
        return job.value.to(direction.device)

    @staticmethod
    def backward(ctx, g):
        made = (None if d is None else (g * d).to(d.dtype) for d in ctx.saved_tensors)
        return None, None, None, *made


class _Kept(torch.autograd.Function):
    """``by_planes`` as a function of the image, the levels and the filters."""

    @staticmethod
    def forward(job: _Job, x, *given):
        total, slope = job.run(x)
        return (total if job.energy else None), (slope if job.gradient else None)

    @staticmethod
    def setup_context(ctx, given, _out):  # apart, as torch.func asks
        ctx.job = given[0]
        ctx.save_for_backward(*given[1:])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, d_total, d_slope):
        x, *given = ctx.saved_tensors
        needs = ctx.needs_input_grad[1:]
        if not _autograd.learning():
            needs = needs[0], *(False for _ in needs[1:])
        if d_total is None and d_slope is None:
            return (None,) * (1 + len(needs))
        if not torch.is_grad_enabled():
            return None, *ctx.job.pull(x, given, d_total, d_slope, needs)
        # To be differentiated again: PyTorch's own, all at once.
        inputs = [v.view_as(v) for v in (x, *given)]
        made = ctx.job.whole(*inputs)
        pairs = [(m, d) for m, d in zip(made, (d_total, d_slope), strict=True) if d is not None]  # fmt: skip # noqa: E501
        wanted = [v for v, n in zip(inputs, needs, strict=True) if n]
        found = iter(torch.autograd.grad([m for m, _ in pairs], wanted, [d for _, d in pairs], create_graph=True, allow_unused=True))  # fmt: skip # noqa: E501
        return None, *(next(found) if n else None for n in needs)
