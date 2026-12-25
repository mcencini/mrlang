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

import ctypes
import functools
import math
import operator
import types
from collections.abc import Sequence

import torch

from ._algebra import _Block, hstack
from ._linop import Coils, Joint, LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator
from ._runtime import series_library
from ._samples import FewSamples, Seen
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
    a: float | Sequence[float] = 880.0,
    b: float = 32.0,
    oversampling: float = 2.0,
    device: torch.device | str = "cpu",
) -> LinearOperator:
    """Coil maps ``(coils, *spatial)`` from a small block of weighted
    coefficients in k-space, ``(coils, *block)``: ``W^-1`` with
    ``W = (1 + a |k|^2)^(b/2)``, ``|k|`` one at the width of k-space, then an
    inverse FFT on a grid ``oversampling`` times as wide.  The size of the
    coefficients is then a Sobolev norm of the maps.  ``a`` may be one number
    an axis.  (BART ``src/noir/utils.c``, ``linop_noir_weights_create``.)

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
            held[device] = weights.to(device), [t.to(device) for t in matrices]
        return held[device]

    def forward(c: torch.Tensor) -> torch.Tensor:
        weights, matrices = on(c.device)
        m = c * weights
        for turns in matrices:  # the first axis goes last each time
            m = torch.tensordot(m, turns, dims=([1], [1]))
        return m.contiguous()

    def adjoint(m: torch.Tensor) -> torch.Tensor:
        weights, matrices = on(m.device)
        for turns in matrices:
            m = torch.tensordot(m, turns.conj(), dims=([1], [0]))
        return m * weights

    W = TorchOp(forward, small, (coils, *spatial), adjoint=adjoint, name="SmoothMaps")
    W.kernels = lambda c: c * on(c.device)[0]
    W.oversampling = oversampling
    return W


class JointCoils(NonlinearOperator):
    """The images of ``model`` as every coil sees them, by coil maps that are
    unknowns too: ``(maps + pages, *spatial) -> (coils, images, *spatial)``.

    ``smooth`` makes the maps from their coefficients: :func:`SmoothMaps` with
    BART's defaults.  Those fill the first places of the last ``pages`` images
    of the unknowns; the places behind them count for nothing and stay as
    they are.  The operator is bilinear in images and maps, and so are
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
    #: too small to keep a card busy; on the host an
    #: image at a time stays in the cache, and is as fast as any more.
    TOGETHER = {"cuda": 16 << 20}

    #: Where the derivative, the coil maps, the encodings and the adjoints of
    #: all images are one line kernel (``Joint``).  4 CPU cores, 3 coils: 200
    #: images of 192 x 192 138 ms against 300 apart, 51 of 386 x 384 246
    #: against 260, at the same memory.  On a card (A40, the same two series)
    #: 40.1 ms against 21.4 apart and 40.4 against 30.2, for 82 and 61 MiB less.
    FUSED = ("cpu",)

    def __init__(self, G: JointCoils, E: _Block, y: torch.Tensor) -> None:
        self.G, self.y = G, y
        self.terms, self.shape = E.terms, tuple(G.ishape)
        #: What a pass over the voxels reads and gathers: maps, and full coil maps.
        self.wide = (G.maps + G.coils, *G.ishape[1:])
        self._groups: list | None = None
        self._series: tuple | None = None
        #: The encodings as tables, where every image has few samples.
        self.few: FewSamples | None = None
        run = getattr(series_library(y.device.type), self._entry(y.device), None)
        if run and FewSamples.serves(E.terms, G.ishape[1:], y.device):
            self.few = FewSamples(E.terms)

    @staticmethod
    def _entry(device: torch.device) -> str:
        return f"mrlang_{device.type}_samples"

    def series(self) -> LinearOperator | None:
        """``E^H E`` for all images, as one convolution, where it is used."""
        if self._series is None:
            N = None
            if self.y.device.type in self.FUSED:
                from ._encodings import series_normal

                N = series_normal(self.terms, self.G.coils)
            self._series = (N,)
        return self._series[0]

    def fused(self, w, s, S) -> LinearOperator | None:
        """``J^H E^H E J`` but for what is the same for every image, as the
        one kernel it was compiled to; None where there is none."""
        from ._runtime import line_kernel

        N = self.series()
        if N is None:
            return None
        J = Joint(w, s, S)
        op = J.H @ N @ J
        return op if line_kernel(op, self.y.device) else None

    @staticmethod
    def serves(G, E, y: torch.Tensor) -> bool:
        return (
            isinstance(G, JointCoils)
            and isinstance(E, _Block)
            and (E.iaxis, E.oaxis, E.inew, E.onew) == (1, 1, True, True)
            and y.dtype == torch.complex64
            and series_library(y.device.type) is not None
        )

    def groups(self) -> list[tuple[int, int, float, LinearOperator]]:
        """The first image of each, how many, and ``a E^H E`` of theirs."""
        if self._groups is None:
            _, *spatial = self.G.model.ishape
            coils, room = self.G.coils, self.TOGETHER.get(self.y.device.type, 0)
            count = room // (8 * coils * math.prod(spatial))
            count = max(1, min(count, len(self.terms)))
            self._groups = []
            for t in range(0, len(self.terms), count):
                terms = self.terms[t : t + count]
                a, N = terms[0][0], None
                if len(terms) > 1 and all(b == a for b, _ in terms):
                    from ._encodings import items_normal

                    # Made for this alone, as the group keeps a copy of them.
                    alone = [A._normal() for _, A in terms]
                    N = items_normal(alone, coils, spatial)
                if N is not None:
                    self._groups.append((t, len(terms), abs(a) ** 2, N))
                    continue
                for i, (b, A) in enumerate(terms):
                    self._groups.append((t + i, 1, abs(b) ** 2, A.N))
        return self._groups

    def step(self, x: torch.Tensor):
        """``J^H E^H (y - E F(x))`` and ``J^H E^H E J``, or None where the
        model's derivative is not a matrix per voxel."""
        p, S = self.G.split(x)
        s, J = self.G.model._approximate(p, None)
        factors = J._factors()
        if len(factors) < 2 or type(factors[0]) is not Mix:
            return None
        # What follows the matrices is the same for every image.
        w, real = factors[0].weights, functools.reduce(operator.matmul, factors[1:])
        if w.shape != (*s.shape[:1], *p.shape):
            return None
        normal = _FramedNormal(self, S, s, w, real)
        out = torch.zeros(self.wide, dtype=s.dtype, device=s.device)
        if self.few is not None:
            z = torch.zeros_like(out)
            z[normal.maps :] = S
            d = z.new_empty((len(self.terms), self.G.coils, self.few.samples))
            normal.encode(z, d, True, False)
            y = self.y.transpose(0, 1).reshape(d.shape)
            # A step from no maps to the maps themselves is the images.
            d.mul_(-self.few.tables["energy"][:, None])
            d.addcmul_(self.few.weights[:, None].conj(), y)
            normal.encode(d, out, False, True)
            return normal.after(out, None), normal
        if normal.fused is not None:
            # A step from no maps to the maps themselves is the images.
            z = torch.zeros_like(out)
            z[normal.maps :] = S
            out -= normal.fused(z)
            for t, (a, A) in enumerate(self.terms):
                r = A.H(self.y[:, t].contiguous()).mul_(a)
                normal.pass_(t, 1, 1.0, True, r, out)
            return normal.after(out, None), normal
        for t, count, scale, N in self.groups():
            images = S[:, None] * s[t : t + count]
            r = N(images.reshape(N.ishape)).reshape(images.shape).mul_(-scale)
            for i, (a, A) in enumerate(self.terms[t : t + count]):
                r[:, i].add_(A.H(self.y[:, t + i].contiguous()), alpha=a)
            normal.pass_(t, count, 1.0, True, r, out)
        return normal.after(out, None), normal


class _FramedNormal(LinearOperator):
    """``J^H E^H E J`` of :class:`FrameByFrame`."""

    _native = True
    _label = "some images at a time"

    def __init__(self, step: FrameByFrame, S, s, w, real: LinearOperator) -> None:
        self.S, self.s, self.w = (v.resolve_conj().contiguous() for v in (S, s, w))
        self.real, self.maps, self.smooth = real, step.G.maps, step.G.smooth
        self.coefficients, self.wide = step.G.coefficients, step.wide
        self.few, self.frames = step.few, len(step.terms)
        self.fused = None if self.few else step.fused(self.w, self.s, self.S)
        self.groups = [] if self.few or self.fused else step.groups()
        self.ishape = self.oshape = step.shape

    @property
    def H(self) -> LinearOperator:
        return self

    def _seen(self, t: int, count: int, factor: float, gather: bool) -> Seen:
        coils, voxels = self.S.shape[0], self.S[0].numel()
        at = [self.S.data_ptr(), self.s[t:].data_ptr(), self.w[t:].data_ptr()]
        real = not self.w.is_complex()
        return Seen(*at, factor, self.maps, coils, count, voxels, real, gather)

    def _library(self) -> tuple:
        """The pass over the voxels, and what follows its arguments."""
        kind = self.S.device.type
        stream = ()
        if kind == "cuda":
            stream = (torch.cuda.current_stream(self.S.device).cuda_stream,)
        return getattr(series_library(kind), f"mrlang_{kind}_series"), stream

    def pass_(self, t: int, count: int, factor: float, gather: bool, x, y) -> None:
        run, stream = self._library()
        seen = self._seen(t, count, factor, gather)
        at = (x.data_ptr(), None, y.data_ptr(), None, ctypes.byref(seen))
        if run(*at, *stream):
            raise RuntimeError("a pass over a series failed or could not be launched")

    def _samples(self, there: bool, back: bool, energy: bool):
        """The encodings of few samples, and what follows their arguments."""
        seen = self._seen(0, self.frames, 1.0, False)
        kind, (_, stream) = self.S.device.type, self._library()
        run = getattr(series_library(kind), f"mrlang_{kind}_samples")
        return run, self.few.problem(seen, there, back, energy), stream

    def encode(self, x, y, there: bool, back: bool, energy: bool = False) -> None:
        """From maps to samples, which it sets, or from either to maps, to
        which it adds."""
        run, problem, stream = self._samples(there, back, energy)
        at = (x.data_ptr(), None, y.data_ptr(), None, ctypes.byref(problem))
        if run(*at, *stream):
            raise RuntimeError("the samples of a series could not be computed")

    def _halves(self) -> list[tuple[bool, bool]]:
        """There and back: at once on the host, where a few images at a time
        stay in the cache."""
        at_once = self.S.device.type == "cpu"
        return [(True, True)] if at_once else [(True, False), (False, True)]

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

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        z = self.before(x, None)
        if self.few is not None:
            out, d = torch.zeros_like(z), None
            for there, back in self._halves():
                if not back:
                    d = z.new_empty((self.frames, len(self.S), self.few.samples))
                given = z if there else d
                self.encode(given, out if back else d, there, back, True)
            return self.after(out, None)
        if self.fused is not None:
            return self.after(self.fused(z), None)
        coils, spatial, out = self.S.shape[0], self.S.shape[1:], torch.zeros_like(z)
        for t, count, scale, N in self.groups:
            u = torch.empty((coils, count, *spatial), dtype=x.dtype, device=x.device)
            self.pass_(t, count, 1.0, False, z, u)
            self.pass_(t, count, scale, True, N(u.reshape(N.ishape)), out)
        return self.after(out, None)

    def _as_steps(self, program, x: int, y: int) -> None:
        """The same as steps of a solver, which then come back to Python only
        for the smooth maps."""
        pool, (run, stream) = program.pool, self._library()
        fn = ctypes.cast(run, ctypes.c_void_p)
        coils, spatial = self.S.shape[0], self.S.shape[1:]
        z, g = pool.temporary(self.wide), pool.temporary(self.wide)
        there = types.SimpleNamespace(ishape=self.ishape, oshape=self.wide)
        back = types.SimpleNamespace(ishape=self.wide, oshape=self.ishape)

        def seen(at: int, to: int, *what) -> None:
            called(fn, at, to, self._seen(*what))

        def called(fn, at: int, to: int, problem) -> None:
            words = [0, 0, 0, 0, ctypes.addressof(problem), *stream]
            program.call(fn, words, 2, at, to, keep=problem)

        program.host(self.before, x, z, "the smooth coil maps", there)
        if self.fused is not None:
            program._add(self.fused, z, g)
        else:
            program.clear(z, g, self.wide)
        if self.few is not None:
            d, halves = None, self._halves()
            if len(halves) > 1:
                d = pool.temporary((self.frames, coils, self.few.samples))
                pool.free.append(d)
            for half in halves:
                run, problem, _ = self._samples(*half, True)
                at, to = z if half[0] else d, g if half[1] else d
                called(ctypes.cast(run, ctypes.c_void_p), at, to, problem)
        for t, count, scale, N in self.groups:
            u = pool.temporary((coils, count, *spatial))
            seen(z, u, t, count, 1.0, False)
            r = pool.temporary((coils, count, *spatial))
            program._add(N, u, r)
            seen(r, g, t, count, scale, True)
            pool.free += [u, r]
        program.host(self.after, g, y, "the smooth coil maps", back)
        pool.free += [z, g]

    def _name(self) -> str:
        return "J.H @ N @ J"
