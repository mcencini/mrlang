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


class Seen(ctypes.Structure):
    """``Problem`` in runtime/series.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("S", "s", "w")],
        ("factor", ctypes.c_double),
        *[(n, ctypes.c_int64) for n in ("maps", "coils", "frames", "voxels")],
        *[(n, ctypes.c_int32) for n in ("real", "gather")],
    ]


class _Problem(ctypes.Structure):
    """``Samples`` in runtime/series.h."""

    _fields_ = [
        ("seen", Seen),
        *[(n, ctypes.c_void_p) for n in "taps first across energy roll turns".split()],
        *[(n, ctypes.c_int64) for n in "samples width rows columns grid".split()],
        *[(n, ctypes.c_int32) for n in ("there", "back")],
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
    #: always without a function per image.  The card's is a guess.
    MOST = {"cpu": 16, "cuda": 8}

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
    def serves(cls, terms, spatial, device: torch.device) -> bool:
        """Whether all encodings are plain transforms along few samples, whose
        way the user left open."""
        first, kind = terms[0][1], device.type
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
        return math.prod(first.samples) <= cls.MOST[kind] * spatial[0]

    def problem(self, seen: Seen, there: bool, back: bool, energy: bool) -> _Problem:
        at = {k: v.data_ptr() for k, v in self.tables.items()}
        if not energy:
            at["energy"] = None
        sizes = (self.samples, self.width, self.rows, self.columns, self.grid)
        return _Problem(seen, *at.values(), *sizes, there, back)
