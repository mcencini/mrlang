"""Wavelet transforms of images of any size, with BART's edges.

The steps are C++ (``runtime/wavelet.h``, from BART's
``src/wavelet/wavelet.c``); here is where every band of every level goes.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence

import torch

from ._linop import _DERIVED
from ._runtime import card_hint, wavelet_library
from ._torchop import TorchOp

_MAX_RANK = 8
_SYNTHESIS, _MIRROR, _PERIODIC = 1, 2, 4

_HAAR = [0.7071067811865476, 0.7071067811865476]
_DB2 = [
    -0.12940952255092145,
    0.22414386804185735,
    0.836516303737469,
    0.48296291314469025,
]
_DB4 = [
    -0.010597401784997278,
    0.032883011666982945,
    0.030841381835986965,
    -0.18703481171888114,
    -0.02798376941698385,
    0.6308807679295904,
    0.7148465705525415,
    0.23037781330885523,
]
# BART's wavelet_cdf44: the analysis pair, then the synthesis pair (reversed).
_CDF44 = (
    [
        [
            0.0,
            0.03782845550726404,
            -0.023849465019556843,
            -0.11062440441843718,
            0.37740285561283066,
            0.85269867900889385,
            0.37740285561283066,
            -0.11062440441843718,
            -0.023849465019556843,
            0.03782845550726404,
        ],
        [
            0.0,
            -0.064538882628697058,
            0.040689417609164058,
            0.41809227322161724,
            -0.7884856164055829,
            0.41809227322161724,
            0.040689417609164058,
            -0.064538882628697058,
            0.0,
            0.0,
        ],
    ],
    [
        [
            0.0,
            0.0,
            -0.064538882628697058,
            -0.040689417609164058,
            0.41809227322161724,
            0.7884856164055829,
            0.41809227322161724,
            -0.040689417609164058,
            -0.064538882628697058,
            0.0,
        ],
        [
            -0.03782845550726404,
            -0.023849465019556843,
            0.11062440441843718,
            0.37740285561283066,
            -0.85269867900889385,
            0.37740285561283066,
            0.11062440441843718,
            -0.023849465019556843,
            -0.03782845550726404,
            0.0,
        ],
    ],
)


def _orthogonal(low: list[float]):
    high = [(-1) ** (r + 1) * a for r, a in enumerate(reversed(low))]
    return [low, high], [low, high]


#: Analysis bank and the transpose of the synthesis bank, each low-pass and
#: high-pass: ``c[j] = sum_r f[r] x[2 j + 1 - r]``.
BANKS = {
    "haar": _orthogonal(_HAAR),
    "dau2": _orthogonal(_DB2),
    "db2": _orthogonal(_DB2),
    "db4": _orthogonal(_DB4),
    "cdf44": _CDF44,
}


class _Step(ctypes.Structure):
    """``Step`` in runtime/wavelet.h."""

    _fields_ = [
        ("axis", ctypes.c_int64),
        ("n", ctypes.c_int64),
        ("high", ctypes.c_int64),
        ("extent", ctypes.c_int64 * _MAX_RANK),
    ]


def _card(t: torch.Tensor) -> bool:
    return t.device.type == "cuda"


class AnyWavelet(TorchOp):
    """Wavelet transform over ``axes`` of any size, as BART's.

    The coefficients are an array of the image's rank, coarsest band first
    along each axis and a few entries larger (a band of ``n`` entries becomes
    two of ``(n + L - 1) // 2`` for a filter of ``L`` taps).  Bands of different
    levels leave gaps between them, which hold zeros.

    ``inverse`` gives the image back.  Near the edges it is not the adjoint
    ``H``: the transform continues the image by its mirror image there, so it
    has more coefficients than are independent.

    Parameters
    ----------
    levels : int, optional
        By default BART's rule: an axis is split again while its low band has
        ``minimum`` entries or more.
    family : ``"dau2"``, ``"haar"``, ``"cdf44"``, ``"db4"``
    edges : ``"mirror"``, as BART, or ``"periodic"``
        Periodic bands have half the entries, so the coefficients are as many
        as the image has entries and there are no gaps; an axis is split only
        while its size is even.  The inverse is then the adjoint, except for
        ``"cdf44"``.
    """

    _label = "compiled wavelet, any size"
    _entry = "mrlang_cuda_wavelet_levels"  # all axes of a level at once, on a card

    def __init__(
        self,
        shape: Sequence[int],
        axes: Sequence[int],
        levels: int | None = None,
        family: str = "dau2",
        minimum: int = 16,
        edges: str = "mirror",
    ) -> None:
        if edges not in ("mirror", "periodic"):
            raise ValueError(f"edges={edges!r}: expected 'mirror' or 'periodic'")
        periodic = edges == "periodic"
        #: What the C++ steps are told, for the transform and for its inverse.
        self.modes = (_PERIODIC, _PERIODIC | _SYNTHESIS) if periodic else (_MIRROR, _SYNTHESIS)  # fmt: skip # noqa: E501
        shape = tuple(shape)
        rank = len(shape)
        self.axes = tuple(sorted({a % rank for a in axes}))
        if family not in BANKS:
            raise ValueError(
                f"wavelet {family!r}: expected one of {', '.join(sorted(BANKS))}"
            )
        self.family = family
        self.taps = taps = len(BANKS[family][0][0])
        #: Both pairs of filters, one after the other.
        self.filters = (ctypes.c_float * (4 * taps))(
            *(f for pair in BANKS[family] for band in pair for f in band)
        )
        # The low band's size at every level, axis by axis.
        sizes = {a: [shape[a]] for a in self.axes}
        plan: list[list[int]] = []
        while levels is None or len(plan) < levels:
            now = [
                a
                for a in self.axes
                if levels is not None
                or not plan
                or sizes[a][-1] >= minimum
                and not (periodic and sizes[a][-1] % 2)
            ]
            if not now:
                break
            for a in now:
                n = sizes[a][-1]
                if n < taps:
                    raise ValueError(
                        f"size {n} along axis {a} at level {len(plan) + 1} is less "
                        f"than the {taps} taps of the {family} filter"
                    )
                if periodic and n % 2:
                    raise ValueError(
                        f"size {n} along axis {a} at level {len(plan) + 1} is odd: "
                        "a periodic step needs an even one"
                    )
                sizes[a].append(n // 2 if periodic else (n + taps - 1) // 2)
            plan.append(now)
        self.levels = len(plan)
        # From the coarsest: how far the bands of a level and those below reach.
        reach = {}
        for a, n in sizes.items():
            ends = [n[-1]]
            for m in reversed(n[1:]):
                ends.append(ends[-1] + m)
            reach[a] = ends[::-1]
        depth = dict.fromkeys(self.axes, 0)
        extent = list(shape)
        steps = []
        for now in plan:
            for a in self.axes:
                extent[a] = sizes[a][depth[a]]
            # The first axis last: the steps along the others go a few places
            # of it at a time (runtime/cpu/sweep.h).
            for a in reversed(now):
                d = depth[a]
                steps.append(_Step(a, sizes[a][d], reach[a][d + 1]))
                # Every axis done has its bands spread out to `reach`.
                steps[-1].extent[:rank] = extent
                extent[a] = reach[a][d]
            for a in now:
                depth[a] += 1
        self.steps = (_Step * len(steps))(*steps)
        self.back = (_Step * len(steps))(*steps[::-1])
        self._corner = tuple(slice(0, n) for n in shape)
        whole = tuple(reach[a][0] if a in reach else n for a, n in enumerate(shape))
        self._dual = False
        # The functions are methods: kept as attributes they would hold ``self``.
        super().__init__(None, shape, whole, name="Wavelet")

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._put_together(x) if self.adjoint else self._split_up(x)

    def _name(self) -> str:
        if self._dual:
            return "Wavelet.inverse" if self.adjoint else "Wavelet.inverse.H"
        return super()._name()

    @property
    def inverse(self):
        """The operator from coefficients to image, which undoes this one."""
        if "_inverse" not in self.__dict__:
            other = object.__new__(AnyWavelet)
            other.__dict__.update(
                {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
            )
            other._dual = True
            other.adjoint = False
            self._inverse = other.H
        return self._inverse

    def _run(self, c: torch.Tensor, steps, mode: int) -> torch.Tensor:
        kind, rank = c.device.type, c.dim()
        lib = wavelet_library(kind)
        if lib is None:
            raise RuntimeError(
                f"the wavelet module is not built for {kind}{card_hint(kind)}"
            )
        # The inverse's adjoint is an analysis with the other pair of filters.
        bank = ctypes.byref(self.filters, 8 * self.taps * int(self._dual))
        stride = (ctypes.c_int64 * rank)(*c.stride())
        mode |= self.modes[0] if not self._dual else self.modes[1] & _PERIODIC
        call = (c.data_ptr(), rank, stride, steps, len(steps), bank, self.taps, mode)
        if kind == "cpu":
            error = lib.mrlang_cpu_wavelet(*call, torch.get_num_threads())
        else:
            with torch.cuda.device(c.device):
                stream = torch.cuda.current_stream().cuda_stream
                error = lib.mrlang_cuda_wavelet(*call, stream)
        if error:
            raise RuntimeError(f"wavelet transform failed: {error.decode()}")
        return c

    def _levels(self, image, c, back: bool, room=None) -> bool:
        """Between an image and its coefficients with all axes of a level in one
        pass, where a card has that.  Going back changes ``c``."""
        periodic = self.modes[0] & _PERIODIC
        edges = periodic or (0 if self._dual else _MIRROR)
        if not _card(image) or len(self.axes) < 2 or back and edges & _MIRROR:
            return False
        lib = wavelet_library("cuda")
        if lib is None or image.dim() > _MAX_RANK:
            return False
        # The filters of the way back come second there.
        at = 8 * self.taps * (int(self._dual) - int(back))
        filters = ctypes.c_void_p(ctypes.addressof(self.filters) + at)
        sizes = [(ctypes.c_int64 * image.dim())(*t.shape) for t in (image, c)]
        modes = (ctypes.c_int32 * 2)(edges, edges | _SYNTHESIS)
        with torch.cuda.device(image.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            code = getattr(lib, self._entry)(
                *(ctypes.c_void_p(t.data_ptr()) for t in (image, c)),
                *(image.dim(), *sizes, None, self.steps),
                *(ctypes.c_int64(len(self.steps)), filters, self.taps, modes),
                *(ctypes.c_float(0.0), int(not back), int(back)),
                *(None if room is None else ctypes.c_void_p(room.data_ptr()), stream),
            )
        if code == 1:
            raise RuntimeError("wavelet transform failed on the card")
        return code == 0

    def _split_up(self, x: torch.Tensor) -> torch.Tensor:
        whole = self.ishape if self.adjoint else self.oshape
        if _card(x) and len(self.axes) > 1:
            x = x.to(torch.complex64).resolve_conj().contiguous()
            c = x.new_zeros(whole)  # what lies between the bands stays so
            low = {s.axis: s.high for s in self.steps[: len(self.axes)]}
            room = math.prod(low.get(a, n) for a, n in enumerate(x.shape))
            if self._levels(x, c, False, x.new_empty(room)):
                return c
            del c
        c = torch.empty(whole, dtype=torch.complex64, device=x.device)
        c[self._corner] = x  # the steps write the rest
        return self._run(c, self.steps, 0)

    def _put_together(self, c: torch.Tensor) -> torch.Tensor:
        c = c.to(torch.complex64, copy=True, memory_format=torch.contiguous_format)
        if _card(c) and len(self.axes) > 1:
            c = c.resolve_conj()
            image = c.new_empty([s.stop for s in self._corner])
            if self._levels(image, c, True):
                return image
            del image
        return self._run(c, self.back, _SYNTHESIS)[self._corner].contiguous()


class Levels(AnyWavelet):
    """``mr.Wavelet`` on a card: all axes of a level in one pass, where the generated
    steps take one along each axis.  A40, 128^3, db4, 3 levels: 0.43 against 1.13 ms."""

    _label = "all axes of a level in one pass"
    _entry = "mrlang_cuda_wavelet_aligned"

    def __init__(self, shape, axes, levels: int, family: str) -> None:
        super().__init__(shape, axes, levels, family, edges="periodic")

    @staticmethod
    def serves(axes: Sequence[int], shape: Sequence[int]) -> bool:
        """Whether the module on this machine has it."""
        lib = wavelet_library("cuda")
        known = 2 <= len(axes) <= 3 and len(shape) <= _MAX_RANK
        return known and lib is not None and hasattr(lib, Levels._entry)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        there = not self.adjoint
        # Going back changes the coefficients.
        x = x.to(torch.complex64, copy=not there).resolve_conj().contiguous()
        out = torch.empty_like(x)
        room = None
        if there:
            half = [n // 2 if a in self.axes else n for a, n in enumerate(x.shape)]
            room = x.new_empty(math.prod(half))
        pair = (x, out) if there else (out, x)
        if not self._levels(*pair, self.adjoint, room):
            raise RuntimeError("the wavelet module does not take this transform")
        return out
