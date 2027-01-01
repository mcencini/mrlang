"""Series in which every image has few samples, such as a spoke of its own:
what ``runtime/series.h`` needs to encode them by a gridded transform along each row
and a plain sum from row to row.

BART's Bloch example has 1000 images of 192 x 192 and 384 samples in each. A
convolution takes a doubled grid of 147456 points there and back for them, and
keeps a function of that size for every image; this way keeps the samples.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence

import torch

from ._linop import LinearOperator
from ._nufft import NUFFT, _psf_settings
from ._runtime import series_library


class Factors:
    """A model's signal and derivative as the few arrays that they are made of, in the
    place of a matrix for each voxel; nothing of the size of the series is held.  Of
    image ``t`` and the unknown ``m``, the maps ``x`` being ``(maps, *spatial)``::

        w[t, m] = L[t] (a[t, m] + b[t, m] exp(-after[t] rates[slot[m]]))
        s[t]    = sum_m w[t, m] x[m]      over m from `linear` on
        w[t, m] = a[t, m] s[t]            for m below `signals`
        L[t]    = exp(-late[t] echo)      or one, without `echo`

    ``rates`` is ``(tissues, *spatial)`` and real, ``echo`` ``(*spatial)`` and
    complex: a decay and a phase."""

    def __init__(
        self,
        x: torch.Tensor,
        a,
        b,
        after,
        rates: torch.Tensor,
        *,
        slot: Sequence[int] | None = None,
        linear: int = 1,
        signals: int = 0,
        late=None,
        echo: torch.Tensor | None = None,
    ) -> None:
        def each(v, dtype=torch.float32):
            return torch.as_tensor(v, dtype=dtype, device=x.device).contiguous()

        self.x, self.rates = (v.resolve_conj().contiguous() for v in (x, rates))
        self.a, self.b = each(a, torch.complex64), each(b, torch.complex64)
        self.after, self.slot = each(after), tuple(slot or [0] * len(x))
        self.linear, self.signals = linear, signals
        self.echo = None if echo is None else echo.resolve_conj().contiguous()
        self.late = None if echo is None else each(late)


class _Change(ctypes.Structure):
    """``Change`` in runtime/series.h."""

    _fields_ = [
        ("word", ctypes.c_int32),
        ("told", ctypes.c_int32),
        ("step", ctypes.c_int64),
    ]


class _Kernel(ctypes.Structure):
    """``Kernel`` in runtime/series.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("fn", "words", "changes")],
        *[(n, ctypes.c_int32) for n in ("count", "changed")],
    ]


def _kernels(calls: list[tuple]) -> tuple:
    """`Between.in_parts` for C++, and what has to outlive it."""
    keep, out = [], (_Kernel * len(calls))()
    for one, (fn, words, changes) in zip(out, calls, strict=True):
        w = (ctypes.c_int64 * len(words))(*words)
        c = (_Change * len(changes))(*changes)
        fn = ctypes.cast(fn, ctypes.c_void_p)
        at = ctypes.addressof(w), ctypes.addressof(c)
        one.__init__(fn, *at, len(words), len(changes))
        keep.append((fn, w, c))
    return out, keep


class _Problem(ctypes.Structure):
    """``Samples`` in runtime/series.h."""

    _fields_ = [
        *[
            (n, ctypes.c_void_p)
            for n in "S made gathered taps first across energy roll turns".split()
        ],
        *[
            (n, ctypes.c_int64)
            for n in "coils frames samples width rows columns grid".split()
        ],
        *[
            (n, ctypes.c_int32)
            for n in "there back tile threads kernels together".split()
        ],
    ]


def _grid(columns: int, ratio: float) -> int:
    """At least ``ratio`` times the columns, and quick for both transforms."""
    lengths = (odd << k for odd in (1, 3, 5) for k in range(1, 20))
    return min(n for n in lengths if n >= ratio * columns)


def _kernel(columns: int, grid: int, width: int):
    """FINUFFT's exponential of a semicircle, as a function of the distance in
    places of the grid, and what the columns are multiplied by for it: one over
    its transform, by Gauss-Legendre quadrature."""
    beta = 0.97 * math.pi * width * (1 - columns / (2 * grid))

    def kernel(u: torch.Tensor) -> torch.Tensor:
        inside = 1 - (2 * u / width) ** 2
        return torch.where(
            inside >= 0, torch.exp(beta * (inside.clamp(min=0).sqrt() - 1)), 0.0
        )

    # The nodes from the Jacobi matrix (Golub and Welsch).
    k = torch.arange(1, 100, dtype=torch.float64)
    J = torch.diag(k / torch.sqrt(4 * k * k - 1), 1)
    nodes, V = torch.linalg.eigh(J + J.T)
    weights = width * V[0] ** 2
    nodes = nodes * width / 2
    x = torch.arange(columns, dtype=torch.float64) - columns // 2
    cosines = torch.cos(2 * math.pi / grid * x[:, None] * nodes)
    return kernel, 1 / (cosines @ (weights * kernel(nodes)))


class FewSamples:
    """The encodings ``a A`` of all images, as tables."""

    #: Up to how many samples a row.  4 CPU cores, 4 coils, 128 to 384 squared:
    #: half the time of a convolution at 2 and 4 samples a row, the same at 16,
    #: always without a function per image.  A40, 8 coils: half the time at 2, 0.7 at
    #: 4, the same at 6 to 8.
    MOST = {"cpu": 16, "cuda": 6}
    #: With known coil maps, whose convolution takes the images together.
    KNOWN = {"cpu": 8, "cuda": 2}
    #: Of a card's block: at most how many columns, and threads (0: by itself).
    BLOCK = (0, 0)

    def __init__(self, terms: list[tuple[complex, LinearOperator]]) -> None:
        first = terms[0][1]
        self.rows, self.columns = first.spatial
        self.samples, self.frames = math.prod(first.samples), len(terms)
        # On the host the smaller grid stays in the first cache.
        tolerance = min(first.tolerance, _psf_settings(first)[0])
        self.grid = _grid(self.columns, 1.25 if tolerance >= 1e-3 else 2)
        self.width = 6
        if tolerance < 1e-3:
            self.width = max(5, 1 + math.ceil(-math.log10(tolerance)))
        device = first.traj.device
        k = torch.stack([A.traj.reshape(-1, 2) for _, A in terms])
        kernel, roll = _kernel(self.columns, self.grid, self.width)
        # An image at a time, as double precision is four times what is kept.
        taps = k.new_empty((*k.shape[:2], self.width), dtype=torch.float32)
        first = k.new_empty(k.shape[:2], dtype=torch.int32)
        places = torch.arange(self.width, device=device)
        for t, x in enumerate(k[..., 0]):
            at = x.double() * (self.grid / self.columns)
            low = torch.ceil(at - self.width / 2)
            taps[t] = kernel(low[:, None] + places - at[:, None])
            first[t] = low.long() % self.grid
        turns = -2 * math.pi / self.grid * torch.arange(self.grid, dtype=torch.float64)
        #: What the samples are multiplied by on the way there.
        self.weights = torch.stack(
            [
                a
                * (A._scale if A.weights is None else A.weights.reshape(-1))
                * torch.ones(self.samples, dtype=torch.complex64, device=device)
                for a, A in terms
            ]
        )
        self.tables = {
            "taps": taps,
            "first": first,
            "across": (k[..., 1] / self.rows).float().contiguous(),
            "energy": self.weights.real**2 + self.weights.imag**2,
            "roll": roll.float().to(device),
            "turns": torch.polar(torch.ones_like(turns), turns).cfloat().to(device),
        }

    @classmethod
    def serves(cls, terms, spatial, device: torch.device, known=False) -> bool:
        """Whether all encodings are plain transforms along few samples, whose
        way the user left open, and the module for it is there.  ``known``:
        so are the coil maps."""
        first, kind = terms[0][1], device.type
        if series_library(kind) is None:
            return False
        if len(spatial) != 2 or min(spatial) < 16 or max(spatial) > 1024:
            return False
        for _, A in terms:
            if not (
                type(A) is NUFFT
                and not A.adjoint
                and A.basis is None
                and A.toeplitz is True
                and not hasattr(A, "_live")
                and A.traj.device.type == kind
                and A.spatial == tuple(spatial)
                and A.samples == first.samples
                and (A.tolerance, A.psf_tolerance)
                == (first.tolerance, first.psf_tolerance)
            ):
                return False
        most = (cls.KNOWN if known else cls.MOST)[kind]
        return math.prod(first.samples) <= most * spatial[0]

    def entry(self):
        """The module's."""
        kind = self.weights.device.type
        return getattr(series_library(kind), f"mrlang_{kind}_samples")

    def stream(self) -> tuple:
        """What follows the arguments of an entry."""
        device = self.weights.device
        if device.type != "cuda":
            return ()
        return (torch.cuda.current_stream(device).cuda_stream,)


class FewSamplesNormal(LinearOperator):
    """``E.H @ E`` for ``count`` images from ``t`` on, seen by coils: by known ones of
    ``maps``, ``(count, *spatial)``, or, for a number of coils, the images of each,
    ``(coils, count, *spatial)``.

    With ``between``, ``J.H @ E.H @ E @ J`` for the derivative ``J`` that these kernels
    are, added to what it is given.  On the host they run on some rows and images at a
    time, inside the encodings, so that the images stay in the cache; from the memory
    and back to it these took a quarter more time (4 CPU cores, 192 x 192, 8 coils).
    On a card the compiler writes the model into the encoding's own kernel
    (`Between.spokes`), and one launch takes all images."""

    _native = True
    _label = "rows transformed, samples summed from row to row, no grid held"

    #: Images that the kernels of a model make together.
    TOGETHER = 4

    def __init__(
        self,
        few: FewSamples,
        maps: torch.Tensor | int,
        t: int = 0,
        count: int | None = None,
        between=None,
    ) -> None:
        self.few, self.t, self.count = few, t, count or few.frames
        self.maps, self.coils, self.between = None, maps, between
        lead = (maps, self.count)
        if isinstance(maps, torch.Tensor):
            self.maps = maps.resolve_conj().to(torch.complex64).contiguous()
            self.coils, lead = len(maps), (self.count,)
        # There and back at once on the host, where a few images at a time stay in
        # the cache.
        self.at_once = few.weights.device.type == "cpu"
        self.entry = few.entry() if between is None or self.at_once else None
        if between is not None:
            lead = (between.maps + maps,)
            if self.at_once:
                self.made, self.gathered = (
                    _kernels(between.in_parts(gather, self.TOGETHER))
                    for gather in (False, True)
                )
            else:
                self._inside(between.spokes())
        self.ishape = self.oshape = (*lead, few.rows, few.columns)
        #: The samples of these images.
        self.samples = (self.count, self.coils, few.samples)

    def _inside(self, kernel: tuple) -> None:
        """Takes a kernel with the model inside."""
        self.at_once, self.entry = False, kernel[0]
        self.made = self.gathered = _kernels([kernel])

    @property
    def H(self) -> LinearOperator:
        return self

    def _problem(self, there: bool, back: bool, energy: bool) -> _Problem:
        few, words = self.few, {}
        for name, v in few.tables.items():
            if name != "energy" or energy:
                words[name] = (v if v.dim() == 1 else v[self.t :]).data_ptr()
        if self.maps is not None:
            words["S"] = self.maps.data_ptr()
        if self.between is not None:
            if not self.at_once:  # nobody makes the coils' images apart
                words["S"] = self.between.S.data_ptr()
            words["made"] = ctypes.addressof(self.made[0])
            words["gathered"] = ctypes.addressof(self.gathered[0])
            words |= {"kernels": len(self.made[0]), "together": self.TOGETHER}
        words |= {n: getattr(few, n) for n in "samples width rows columns grid".split()}
        words |= dict(zip(("tile", "threads"), few.BLOCK, strict=True))
        words |= {"coils": self.coils, "frames": self.count}
        return _Problem(there=there, back=back, **words)

    def _record_stream(self, stream):
        for v in self.few.tables.values():
            v.record_stream(stream)
        if self.maps is not None:
            self.maps.record_stream(stream)
        if self.between is not None:
            self.between._record_stream(stream)

    def run(self, x: torch.Tensor, y: torch.Tensor, *ways: bool) -> torch.Tensor:
        """From images to samples, or from either to images, which may be the same.
        ``ways``: there, back, and whether the way back is of the samples times their
        energy."""
        if x.is_cuda:
            stream = torch.cuda.current_stream(x.device)
            self._record_stream(stream)
            x.record_stream(stream)
            y.record_stream(stream)
        problem = self._problem(*ways)
        at = (x.data_ptr(), None, y.data_ptr(), None, ctypes.byref(problem))
        if self.entry(*at, *self.few.stream()):
            raise RuntimeError("the samples of a series could not be computed")
        return y

    def misfit(self, x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
        """``E.H (y - E x)`` for samples ``y``; ``out`` may be ``x``."""
        few, own = self.few, slice(self.t, self.t + self.count)
        d = self.run(x, x.new_empty(self.samples), True, False, False)
        d.mul_(-few.tables["energy"][own, None])
        d.addcmul_(few.weights[own, None].conj(), y.reshape(d.shape))
        self.run(d, out, False, True, False)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.contiguous(), x.new_zeros(self.oshape)
        if self.at_once:
            return self.run(x, y, True, True, True)
        d = self.run(x, x.new_empty(self.samples), True, False, True)
        return self.run(d, y, False, True, True)

    def _as_steps(self, program, x: int, y: int) -> None:
        run, stream = self.entry, self.few.stream()

        def step(at: int, to: int, there: bool, back: bool) -> None:
            problem = self._problem(there, back, True)
            words = [0, 0, 0, 0, ctypes.addressof(problem), *stream]
            fn, keep = ctypes.cast(run, ctypes.c_void_p), (problem, self)
            program.call(fn, words, 2, at, to, keep=keep)

        if self.at_once:
            return step(x, y, True, True)
        d = program.pool.temporary(self.samples)
        step(x, d, True, False)
        step(d, y, False, True)
        program.pool.free.append(d)

    def _name(self) -> str:
        return "A.N"
