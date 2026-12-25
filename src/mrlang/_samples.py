"""Series in which every image has few samples, such as a spoke of its own:
what ``runtime/series.h`` needs to encode them by a gridded transform along the
columns and a plain sum along the rows.

BART's Bloch example has 1000 images of 192 x 192 and 384 samples in each. A
convolution takes a doubled grid of 147456 points there and back for them, and
keeps a function of that size for every image; this way keeps the samples.
"""

from __future__ import annotations

import ctypes
import math

import torch

from ._linop import LinearOperator
from ._nufft import NUFFT, _psf_settings
from ._runtime import series_library


class Seen(ctypes.Structure):
    """``Problem`` in runtime/series.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("S", "s", "w")],
        ("factor", ctypes.c_double),
        *[(n, ctypes.c_int64) for n in ("maps", "coils", "frames", "voxels")],
        *[(n, ctypes.c_int32) for n in ("real", "gather")],
    ]


class _Product(ctypes.Structure):
    """``Product`` in runtime/series.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in "L D x a b at slot rates after".split()],
        *[(n, ctypes.c_int64) for n in ("slots", "signals", "linear")],
    ]


class Factors:
    """A model's signal and derivative as the few arrays that they are made of
    (``Product`` in runtime/series.h, where the names are explained), in the
    place of a matrix for each voxel.  ``L`` is ``(echoes, *spatial)``, ``D``
    ``(times, slots, *spatial)``, ``x`` ``(maps, *spatial)``, ``a`` and ``b``
    ``(images, maps)``.  ``L`` may be None, for ones, and ``D`` None with ``rates``
    ``(slots, *spatial)`` and the times ``after``: then nothing of the size of the
    series is held."""

    REAL = 2  # what `Seen.real` says of it

    def __init__(
        self, L, D, x, a, b, at, slot, signals: int, linear: int, rates=None, after=None
    ) -> None:
        device, dtype = x.device, torch.complex64
        a, b = (torch.as_tensor(v, dtype=dtype, device=device) for v in (a, b))
        at, slot = (
            torch.as_tensor(v, dtype=torch.int32, device=device) for v in (at, slot)
        )
        if after is not None:
            after = torch.as_tensor(after, dtype=torch.float32, device=device)
        self.arrays = [
            v if v is None else v.resolve_conj().contiguous()
            for v in (L, D, x, a, b, at, slot, rates, after)
        ]
        self.sizes = len(rates) if D is None else D.shape[1], signals, linear
        self._from: dict[int, _Product] = {}

    def of(self, t: int) -> _Product:
        """The images from ``t`` on; kept, as kernels are given its address."""
        if t not in self._from:
            L, D, x, a, b, at, *rest = self.arrays
            each = L, D, x, a[t:], b[t:], at[t:], *rest
            at = (v if v is None else v.data_ptr() for v in each)
            self._from[t] = _Product(*at, *self.sizes)
        return self._from[t]

    @staticmethod
    def serves(kind: str) -> bool:
        return hasattr(series_library(kind), f"mrlang_{kind}_series_decays")


class _Problem(ctypes.Structure):
    """``Samples`` in runtime/series.h."""

    _fields_ = [
        ("seen", Seen),
        *[(n, ctypes.c_void_p) for n in "taps first across energy roll turns".split()],
        *[(n, ctypes.c_int64) for n in "samples width rows columns grid".split()],
        *[(n, ctypes.c_int32) for n in "there back tile threads".split()],
    ]


def _grid(rows: int, ratio: float) -> int:
    """At least ``ratio`` times the rows, and quick for both transforms."""
    lengths = (odd << k for odd in (1, 3, 5) for k in range(1, 20))
    return min(n for n in lengths if n >= ratio * rows)


def _kernel(rows: int, grid: int, width: int):
    """FINUFFT's exponential of a semicircle, as a function of the distance in
    places of the grid, and what the rows are multiplied by for it: one over
    its transform, by Gauss-Legendre quadrature."""
    beta = 0.97 * math.pi * width * (1 - rows / (2 * grid))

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
    y = torch.arange(rows, dtype=torch.float64) - rows // 2
    cosines = torch.cos(2 * math.pi / grid * y[:, None] * nodes)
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
        self.grid = _grid(self.rows, 1.25 if tolerance >= 1e-3 else 2)
        self.width = 6
        if tolerance < 1e-3:
            self.width = max(5, 1 + math.ceil(-math.log10(tolerance)))
        device = first.traj.device
        k = torch.stack([A.traj.reshape(-1, 2) for _, A in terms])
        kernel, roll = _kernel(self.rows, self.grid, self.width)
        # An image at a time, as double precision is four times what is kept.
        taps = k.new_empty((*k.shape[:2], self.width), dtype=torch.float32)
        first = k.new_empty(k.shape[:2], dtype=torch.int32)
        places = torch.arange(self.width, device=device)
        for t, (_, y) in enumerate(k.double().unbind(-1) for k in k):
            at = y * (self.grid / self.rows)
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
            "across": (k[..., 0] / self.columns).float().contiguous(),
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
        if not hasattr(series_library(kind), f"mrlang_{kind}_few_samples"):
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

    def problem(self, seen: Seen, there: bool, back: bool, energy: bool) -> _Problem:
        at = {k: v.data_ptr() for k, v in self.tables.items()}
        if not energy:
            at["energy"] = None
        sizes = (self.samples, self.width, self.rows, self.columns, self.grid)
        return _Problem(seen, *at.values(), *sizes, there, back, *self.BLOCK)

    def _call(self) -> tuple:
        """The module's entry, and what follows its arguments."""
        device = self.weights.device
        run = getattr(series_library(device.type), f"mrlang_{device.type}_few_samples")
        if device.type != "cuda":
            return run, ()
        return run, (torch.cuda.current_stream(device).cuda_stream,)

    def encode(self, seen, x, y, there: bool, back: bool, energy=False) -> None:
        """From images to samples, which it sets, or from either to images, to
        which it adds."""
        (run, stream), problem = self._call(), self.problem(seen, there, back, energy)
        at = (x.data_ptr(), None, y.data_ptr(), None, ctypes.byref(problem))
        if run(*at, *stream):
            raise RuntimeError("the samples of a series could not be computed")

    def _halves(self) -> list[tuple[bool, bool]]:
        """There and back: at once on the host, where a few images at a time
        stay in the cache."""
        at_once = self.weights.device.type == "cpu"
        return [(True, True)] if at_once else [(True, False), (False, True)]

    def normal(self, seen: Seen, x: torch.Tensor, y: torch.Tensor) -> None:
        """The encodings and their adjoints, added to ``y``."""
        d = None
        for there, back in self._halves():
            if not back:
                d = x.new_empty((self.frames, seen.coils, self.samples))
            self.encode(seen, x if there else d, y if back else d, there, back, True)

    def add_normal(self, program, seen: Seen, x: int, y: int) -> None:
        """The same as steps of a solver."""
        (run, stream), d, halves = self._call(), None, self._halves()
        if len(halves) > 1:
            d = program.pool.temporary((self.frames, seen.coils, self.samples))
            program.pool.free.append(d)
        for there, back in halves:
            problem = self.problem(seen, there, back, True)
            words = [0, 0, 0, 0, ctypes.addressof(problem), *stream]
            at, to = x if there else d, y if back else d
            keep = problem, self
            program.call(ctypes.cast(run, ctypes.c_void_p), words, 2, at, to, keep=keep)


class FewSamplesNormal(LinearOperator):
    """``C.H @ E.H @ E @ C`` for ``(images, *spatial)`` seen by known coils."""

    _native = True
    _label = "columns transformed, samples summed along the rows, no grid held"

    def __init__(self, few: FewSamples, maps: torch.Tensor) -> None:
        self.few, self.maps = few, maps.resolve_conj().to(torch.complex64).contiguous()
        self.ishape = self.oshape = (few.frames, *maps.shape[1:])

    @property
    def H(self) -> LinearOperator:
        return self

    def _seen(self) -> Seen:
        coils, voxels = self.maps.shape[0], self.maps[0].numel()
        at = self.maps.data_ptr(), None, None
        return Seen(*at, 1.0, 0, coils, self.few.frames, voxels, True, False)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros_like(x)
        self.few.normal(self._seen(), x, y)
        return y

    def _as_steps(self, program, x: int, y: int) -> None:
        program.clear(x, y, self.ishape)
        self.few.add_normal(program, self._seen(), x, y)

    def _name(self) -> str:
        return "A.N"
