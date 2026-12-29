"""Sparsifying transforms and proximal operators for priors.

The wavelet transform is compiled (one kernel for all levels and axes); the
locally-low-rank threshold is compiled for small matrices and PyTorch code for
large ones.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import struct
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from ._autograd import LINEAR, Once, recorded
from ._linop import Dwt, _Compose
from ._runtime import block_steps_library, low_rank_library
from ._torchop import TorchOp

# Orthogonal scaling filters (Daubechies), low-pass analysis coefficients.
_FILTERS = {
    "haar": [0.7071067811865476, 0.7071067811865476],
    "db2": [
        0.48296291314469025,
        0.836516303737469,
        0.22414386804185735,
        -0.12940952255092145,
    ],
    "db4": [
        0.23037781330885523,
        0.7148465705525415,
        0.6308807679295904,
        -0.02798376941698385,
        -0.18703481171888114,
        0.030841381835986965,
        0.032883011666982945,
        -0.010597401784997278,
    ],
}


def _bank(name: str, like: torch.Tensor) -> torch.Tensor:
    h = torch.tensor(_FILTERS[name], dtype=like.dtype, device=like.device)
    g = h.flip(0).clone()
    g[1::2] *= -1  # g[j] = (-1)^j h[L-1-j]
    return torch.stack([h, g])[:, None]  # (2, 1, L)


def _analysis(x: torch.Tensor, axis: int, bank: torch.Tensor) -> torch.Tensor:
    """One periodic, orthogonal analysis step along ``axis`` of a real
    tensor: the first half of the result is low-pass, the second high-pass."""
    x = torch.movedim(x, axis, -1)
    shape = x.shape
    n, L = shape[-1], bank.shape[-1]
    flat = x.reshape(-1, 1, n)
    if L > 2:
        flat = torch.cat([flat, flat[..., : L - 2]], -1)
    out = torch.nn.functional.conv1d(flat, bank, stride=2)  # (B, 2, n/2)
    return torch.movedim(out.reshape(*shape[:-1], n), -1, axis)


def _synthesis(c: torch.Tensor, axis: int, bank: torch.Tensor) -> torch.Tensor:
    """The transpose (and inverse) of ``_analysis``."""
    c = torch.movedim(c, axis, -1)
    shape = c.shape
    n, L = shape[-1], bank.shape[-1]
    out = torch.nn.functional.conv_transpose1d(
        c.reshape(-1, 2, n // 2), bank, stride=2
    )  # (B, 1, n + L - 2)
    if L > 2:
        out = out[..., :n] + torch.nn.functional.pad(
            out[..., n:], (0, 2 * n - out.shape[-1])
        )
    return torch.movedim(out.reshape(shape), -1, axis)


class TorchWavelet(TorchOp):
    """The same transform as ``Wavelet`` written with PyTorch convolutions;
    kept as the reference the compiled one is tested against."""

    _label = "PyTorch wavelet, not fused"

    def __init__(
        self,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        levels: int = 3,
        wavelet: str = "db4",
    ) -> None:
        shape = tuple(shape)
        rank = len(shape)
        self.axes = tuple(
            sorted(a % rank for a in (range(rank) if axes is None else axes))
        )
        if wavelet not in _FILTERS:
            raise ValueError(
                f"wavelet {wavelet!r}: expected one of {', '.join(_FILTERS)}"
            )
        for a in self.axes:
            if shape[a] % (2**levels):
                raise ValueError(
                    f"size {shape[a]} along axis {a} is not divisible by 2**{levels}"
                )
        self.levels, self.wavelet = levels, wavelet
        super().__init__(
            self._forward_impl, shape, shape, adjoint=self._adjoint_impl, name="Wavelet"
        )

    def _blocks(self):
        for level in range(self.levels):
            yield tuple(
                slice(0, self.ishape[d] >> level) if d in self.axes else slice(None)
                for d in range(len(self.ishape))
            )

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.view_as_real(
            x.to(torch.complex64)
        ).clone()  # trailing (re, im) rides along
        bank = _bank(self.wavelet, out)
        for block in self._blocks():
            part = out[block]
            for a in self.axes:
                part = _analysis(part, a, bank)
            out[block] = part
        return torch.view_as_complex(out)

    def _adjoint_impl(self, c: torch.Tensor) -> torch.Tensor:
        out = torch.view_as_real(c.to(torch.complex64)).clone()
        bank = _bank(self.wavelet, out)
        for block in reversed(list(self._blocks())):
            part = out[block]
            for a in reversed(self.axes):
                part = _synthesis(part, a, bank)
            out[block] = part
        return torch.view_as_complex(out)


class Wavelet(_Compose):
    """Orthogonal periodic wavelet transform over ``axes``; the coefficients
    have the shape of the input, coarsest scale first along each axis.

    Compiled: all levels and axes are one kernel, and the filters are data,
    so every wavelet of every length shares it.  Its adjoint is its inverse,
    so with a sparsity prior on the coefficients ``fista`` and ``admm`` apply
    directly.  Every transformed size must be divisible by ``2 ** levels``.
    """

    def __init__(
        self,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        levels: int = 3,
        wavelet: str = "db4",
    ) -> None:
        shape = tuple(shape)
        rank = len(shape)
        self.axes = tuple(
            sorted(a % rank for a in (range(rank) if axes is None else axes))
        )
        if wavelet not in _FILTERS:
            raise ValueError(
                f"wavelet {wavelet!r}: expected one of {', '.join(_FILTERS)}"
            )
        for a in self.axes:
            if shape[a] % (2**levels):
                raise ValueError(
                    f"size {shape[a]} along axis {a} is not divisible by 2**{levels}"
                )
        self.levels, self.wavelet = levels, wavelet
        bank = _bank(wavelet, torch.zeros(1))[:, 0].contiguous()
        steps, shared = [], {}
        for level in range(levels):
            extents = tuple(
                n >> level if d in self.axes else n for d, n in enumerate(shape)
            )
            steps += [Dwt(shape, a, extents, bank, shared) for a in self.axes]
        super().__init__(list(reversed(steps)))  # the last factor acts first


def _blocks(
    x: torch.Tensor,
    block: int | Sequence[int],
    axes: Sequence[int],
    joint_axes: Sequence[int] | None,
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """``x`` cut into blocks, as matrices ``(.., joint, voxels of a block)``,
    and the function that puts such matrices back together."""
    rank = x.dim()
    axes = [a % rank for a in axes]
    if joint_axes is None:
        joint = [a for a in range(rank) if a not in axes]
    else:
        joint = [a % rank for a in joint_axes]
    rest = [a for a in range(rank) if a not in axes and a not in joint]
    edges = [block] * len(axes) if isinstance(block, int) else list(block)
    for a, b in zip(axes, edges, strict=True):
        if x.shape[a] % b:
            raise ValueError(
                f"size {x.shape[a]} along axis {a} is not divisible by the block size {b}"  # noqa: E501
            )
    order = rest + joint + axes
    moved = x.permute(order)
    nr, nj = len(rest), len(joint)
    grid = [n // b for n, b in zip(moved.shape[nr + nj :], edges, strict=True)]
    split = moved.reshape(
        *moved.shape[: nr + nj],
        *(n for pair in zip(grid, edges, strict=True) for n in pair),
    )
    counts = [nr + nj + 2 * i for i in range(len(axes))]
    inner = [c + 1 for c in counts]
    perm = [*range(nr), *counts, *range(nr, nr + nj), *inner]
    cut = split.permute(perm)
    mats = cut.reshape(
        *cut.shape[: nr + len(axes)],
        math.prod(moved.shape[nr : nr + nj]),
        math.prod(edges),
    )

    def back(m: torch.Tensor) -> torch.Tensor:
        inverse = sorted(range(len(perm)), key=perm.__getitem__)
        out = m.reshape(cut.shape).permute(inverse).reshape(moved.shape)
        return out.permute(sorted(range(rank), key=order.__getitem__)).contiguous()

    return mats, back


# How many blocks are decomposed at a time.  On CUDA, torch.linalg.eigh takes
# about 0.55 MiB of workspace per matrix, whatever its size (measured from 5x5
# to 20x20 on an RTX 4060): 4096 blocks at once took 2.2 GiB, 256 take 140 MiB.
_BLOCKS_AT_ONCE = 256


def _shrink(mats: torch.Tensor, t: float) -> torch.Tensor:
    """``mats`` (.., m, n) with their singular values shrunk by ``t``."""
    return _spectrum(mats, t)[0]


def _spectrum(mats: torch.Tensor, t: float):
    """The shrunk matrices, and what their derivative needs: the eigenvalues
    and vectors of the smaller Gram matrix, and whether that is M M^H."""
    wide = mats.shape[-2] <= mats.shape[-1]
    gram = mats @ mats.mH if wide else mats.mH @ mats
    values, vectors = torch.linalg.eigh(gram)
    s = values.clamp(min=0).sqrt()
    keep = 1.0 - t / s.clamp(min=t)  # max(s - t, 0) / s
    shrink = (vectors * keep[..., None, :].to(vectors.dtype)) @ vectors.mH
    return (shrink @ mats if wide else mats @ shrink), s, vectors, wide


class _SpectralShrink(torch.autograd.Function):
    """``_shrink``, with the derivative of ``f(M M^H) M`` for ``f(s^2) =
    max(1 - t / s, 0)``.  The derivative of a matrix function is written with
    divided differences of ``f``, which stay finite where singular values
    coincide or vanish; those of single eigenvectors, which automatic
    differentiation of ``eigh`` uses, do not.  (Daleckii and Krein's formula;
    neither BART nor bartorch differentiates this prior.)"""

    @staticmethod
    def forward(ctx, mats, t):
        out, s, V, wide = _spectrum(mats, float(t))
        ctx.save_for_backward(mats, s, V)
        ctx.t, ctx.wide, ctx.linear = float(t), wide, LINEAR.get()
        ctx.save_for_forward(mats, s, V)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def _differences(s: torch.Tensor, t: float) -> torch.Tensor:
        """(f(a^2) - f(b^2)) / (a^2 - b^2) for every pair, and f' on the
        diagonal, in a form without cancellation."""
        a, b = s[..., :, None], s[..., None, :]
        on_a, on_b = a > t, b > t
        high, low = torch.maximum(a, b), torch.minimum(a, b)
        both = t / (a * b * (a + b)).clamp(min=torch.finfo(s.dtype).tiny)
        gap = (high.square() - low.square()).clamp(min=torch.finfo(s.dtype).tiny)
        one = (1.0 - t / high.clamp(min=t)) / gap
        return torch.where(on_a & on_b, both, torch.where(on_a | on_b, one, 0.0))

    @classmethod
    def _apply_derivative(cls, m, s, V, wide, t, dm, dt):
        """The derivative along ``dm`` and ``dt``; self-adjoint in ``dm``."""
        if not wide:  # f(M M^H) M = (f(M^H M) M^H)^H
            out = cls._apply_derivative(m.mH, s, V, True, t, None if dm is None else dm.mH, dt)  # fmt: skip # noqa: E501
            return out.mH
        out = 0.0
        if dm is not None:
            keep = (1.0 - t / s.clamp(min=t))[..., None].to(V.dtype)
            half = V.mH @ dm @ m.mH @ V
            inner = cls._differences(s, t).to(V.dtype) * (half + half.mH)
            out = V @ (keep * (V.mH @ dm) + inner @ (V.mH @ m))
        if dt is not None:
            slope = torch.where(s > t, -1.0 / s.clamp(min=t), 0.0)[..., None]
            out = out + V @ (dt * slope.to(V.dtype) * (V.mH @ m))
        return out

    @classmethod
    def backward(cls, ctx, g):
        if g is None:
            return None, None
        m, s, V = ctx.saved_tensors
        if g.requires_grad and torch.is_grad_enabled():
            if not ctx.linear:
                raise RuntimeError("the low-rank prior has no second derivative")
            m = m.detach()  # what follows is recorded as linear in g
        dm = dt = None
        if ctx.needs_input_grad[0]:
            dm = cls._apply_derivative(m, s, V, ctx.wide, ctx.t, g, None)
        if ctx.needs_input_grad[1]:
            along = cls._apply_derivative(m, s, V, ctx.wide, ctx.t, None, 1.0)
            dt = (g.conj() * along).sum().real
        return dm, dt

    @classmethod
    def jvp(cls, ctx, dm, dt):
        m, s, V = ctx.saved_tensors
        return cls._apply_derivative(m, s, V, ctx.wide, ctx.t, dm, dt)


# Sides of the matrices the compiled module takes: what fits in a card's
# shared memory.  On the CPU it is faster than LAPACK up to here (4 cores: 12
# times for 5x5, 4 times for 20x20, equal for 48x48; without AVX2, to about 32).
_COMPILED_UP_TO = {"cuda": 48, "cpu": 48}


def _rows(shape, block, axes, joint_axes, strides, shifts, window) -> list[int]:
    """An array cut into blocks as runtime/blocks.h reads it: for every axis its
    role (0 independent, 1 joint, 2 cut into blocks), size, stride, shift, and
    the sides of a block and of its ``window`` (the block; 0: a mean over every
    grid)."""
    rank = len(shape)
    if strides is None:  # contiguous
        strides = [math.prod(shape[a + 1 :]) for a in range(rank)]
    axes = [a % rank for a in axes]
    block = [block] * len(axes) if isinstance(block, int) else list(block)
    window = block if window is None else [min(window, b) for b in block]
    joint = _joint(rank, axes, joint_axes)
    rows = []
    for a in range(rank):
        group = 2 if a in axes else 1 if a in joint else 0
        rows += [group, shape[a], strides[a]]
        if a in axes:
            d = axes.index(a)
            rows += [shifts[d] if shifts else 0, block[d], window[d]]
        else:
            rows += [0, 0, 0]
    return rows


def _joint(rank: int, axes: Sequence[int], joint_axes: Sequence[int] | None):
    """``joint_axes``, by default those not in ``axes``."""
    if joint_axes is None:
        return [a for a in range(rank) if a not in axes]
    return [a % rank for a in joint_axes]


def _low_rank_table(
    shape, kind, block, axes, joint_axes, strides=None, shifts=None, window=None
) -> ctypes.Array | None:
    """The compiled shrinkage's description of an array (``_rows``).  None where
    that module does not apply."""
    rank = len(shape)
    if kind not in _COMPILED_UP_TO or not math.prod(shape):
        return None
    axes = [a % rank for a in axes]
    block = [block] * len(axes) if isinstance(block, int) else list(block)
    joint = _joint(rank, axes, joint_axes)
    side = min(math.prod(shape[a] for a in joint), math.prod(block))
    if side > _COMPILED_UP_TO[kind]:
        return None
    if low_rank_library(kind) is None:
        return None
    rows = _rows(shape, block, axes, joint_axes, strides, shifts, window)
    table = (ctypes.c_int64 * len(rows))(*rows)
    return table if _low_rank_room(kind, table) >= 0 else None


def _low_rank_room(kind: str, table: ctypes.Array, derivative: bool = False) -> int:
    """How many complex numbers the compiled shrinkage works in, where a block's
    window is not all of it; -1 where it has no way."""
    lib = low_rank_library(kind)
    return getattr(lib, f"mrlang_{kind}_low_rank_room")(
        *(len(table) // 6, table, int(derivative))
    )


def _fits(x: torch.Tensor, window: int | None) -> bool:
    """Whether a compiled step on blocks can replace ``x``."""
    return not (
        x.dtype != torch.complex64
        or x.is_conj()
        or (torch.is_grad_enabled() and x.requires_grad)
        or 0 in x.stride()  # expanded: entries share memory
        or (window is not None and not x.is_contiguous())
    )


def _shrink_in_place(
    x: torch.Tensor,
    t: float,
    block: int | Sequence[int],
    axes: Sequence[int],
    joint_axes: Sequence[int] | None,
    shifts: Sequence[int] | None = None,
    window: int | None = None,
) -> bool:
    """``low_rank_threshold`` in the storage of ``x``, without any workspace,
    on the grid of blocks starting at ``shifts`` (cyclically).  With ``window``,
    each block only gives that many entries in its middle; with 0, the result is
    the mean over all such grids: both need working memory.  False, with ``x``
    untouched, where the compiled module does not apply."""
    kind = x.device.type
    if not _fits(x, window):
        return False
    table = _low_rank_table(
        *(x.shape, kind, block, axes, joint_axes, x.stride(), shifts, window)
    )
    if table is None:
        return False
    room = None if window is None else _low_rank_room(kind, table)
    _in_place("low_rank", low_rank_library(kind), x, table, t, room)
    return True


def _in_place(name: str, lib, x: torch.Tensor, table, t: float, room: int | None):
    """The step ``name`` of ``lib`` on ``x``, with ``room`` numbers to work in."""
    room = x.new_empty(room) if room else None
    at = None if room is None else room.data_ptr()
    fn = getattr(lib, f"mrlang_{x.device.type}_{name}")
    _run_on_blocks(fn, x, (x.data_ptr(), x.dim(), table, t, at))


def _run_on_blocks(fn, x: torch.Tensor, call: tuple) -> None:
    if x.device.type == "cpu":
        error = fn(*call, torch.get_num_threads())
    else:
        with torch.cuda.device(x.device):
            error = fn(*call, torch.cuda.current_stream().cuda_stream)
    if error:
        raise RuntimeError(f"a step on image blocks failed: {error.decode()}")


# Of the smaller side of the matrices: a third one has to fit in a card's memory.
_DERIVATIVE_UP_TO = {"cuda": 40, "cpu": 48}


class _StepOnBlocks:
    """What the compiled steps on blocks share as functions of autograd: they keep
    nothing but ``x``, and the derivative replaces the gradient."""

    @staticmethod
    def step(ctx, name, lib, x, t, table, room, room_back):
        """``room``, ``room_back``: numbers that the step and its derivative work in."""
        x = x.detach().resolve_conj().contiguous()
        ctx.save_for_backward(x)
        ctx.on_blocks = name, lib, float(t), table, room_back
        ctx.like = (t.device, t.dtype) if isinstance(t, torch.Tensor) else ("cpu",)
        ctx.set_materialize_grads(False)
        out = x.clone()
        _in_place(name, lib, out, table, float(t), room)
        return out

    @staticmethod
    def back(ctx, g):
        if g is None:
            return None, None
        (x,) = ctx.saved_tensors
        name, lib, t, table, room = ctx.on_blocks
        g = g.resolve_conj().to(torch.complex64, copy=True)
        g = g.contiguous()
        room = x.new_empty(room) if room else None
        slope = torch.zeros((), dtype=torch.float64, device=x.device)
        at = [None if v is None else v.data_ptr() for v in (g, slope, room)]
        fn = getattr(lib, f"mrlang_{x.device.type}_{name}_derivative")
        _run_on_blocks(fn, x, (x.data_ptr(), x.dim(), table, t, *at))
        return g, slope.to(*ctx.like) if ctx.needs_input_grad[1] else None


class _LowRankStep(Once):
    """The compiled shrinkage with its derivative: ``_SpectralShrink`` for all
    blocks, in place of the gradient and with nothing kept but ``x``."""

    @staticmethod
    def applies(x: torch.Tensor, table: ctypes.Array | None, window: int | None):
        """Whether it does for a table of ``_low_rank_table``."""
        covers = _LowRankStep.covers(x.device.type, table, window)
        return covers and x.dtype == torch.complex64

    @staticmethod
    def covers(kind: str, table: ctypes.Array | None, window: int | None) -> bool:
        """The same for arrays of complex64.  A window is not taken from a block by a
        map that is its own adjoint."""
        if table is None or window:
            return False
        rows = [table[i : i + 6] for i in range(0, len(table), 6)]
        joint = math.prod(r[1] for r in rows if r[0] == 1)
        voxels = math.prod(r[4] for r in rows if r[0] == 2)
        if min(joint, voxels) > _DERIVATIVE_UP_TO[kind]:
            return False
        return _low_rank_room(kind, table, True) >= 0

    @staticmethod
    def forward(ctx, x, t, table, window):
        kind, room = x.device.type, (None, None)
        if window is not None:
            room = (_low_rank_room(kind, table, d) for d in (False, True))
        lib = low_rank_library(kind)
        return _StepOnBlocks.step(ctx, "low_rank", lib, x, t, table, *room)

    @staticmethod
    def backward(ctx, g):
        return *_StepOnBlocks.back(ctx, g), None, None


#: Steps on a block, as runtime/block_steps.h numbers them.
TURN, SOFTEN, LOWER = range(3)


class BlockStep(NamedTuple):
    """One step on a block (runtime/block_steps.h): ``TURN`` by a real ``matrix`` along
    ``axis``, one of the blocked axes, or with ``back`` by its transpose; ``SOFTEN`` the
    size of the numbers by ``per`` times the threshold, that of all joint entries of a
    voxel ``together`` or of each alone; or ``LOWER`` the singular values by that.
    With ``shape`` they are not lowered but multiplied by
    ``a + b (t / s) + c (t / s)^2`` of their size: rows of the size over t
    up to which one holds, a, b and c."""

    what: int
    axis: int = 0
    matrix: torch.Tensor | None = None
    back: bool = False
    together: bool = True
    per: float = 1.0
    shape: tuple[tuple[float, ...], ...] | None = None


def mirrored(steps: Sequence[BlockStep]) -> bool:
    """Whether the derivative of the steps is its own adjoint for sure: one threshold in
    the middle of turns, each along another axis, and the same turns back."""
    middle = [i for i, s in enumerate(steps) if s.what != TURN]
    if len(middle) != 1:
        return False

    def turns(some, other: bool):
        # A matrix that is its own transpose turns back as it turns.
        found = {
            s.axis: (
                id(s.matrix),
                s.back != other or torch.equal(s.matrix, s.matrix.mT),
            )
            for s in some
        }
        return found if len(found) == len(some) else None

    before, behind = steps[: middle[0]], steps[middle[0] + 1 :]
    found = turns(before, False)
    return found is not None and found == turns(behind, True)


def _block_steps_table(
    shape, kind, block, axes, joint_axes, steps, strides=None, shifts=None, mean=False
) -> ctypes.Array | None:
    """``_rows`` for the module that takes a list of steps, and behind them the list and
    its matrices.  ``mean``: over every grid.  None where that module does not apply."""
    lib = block_steps_library(kind)
    if lib is None or not math.prod(shape):
        return None
    rows = _rows(shape, block, axes, joint_axes, strides, shifts, 0 if mean else None)
    # The module has the blocked axes in the order of the image.
    order = sorted(range(len(axes)), key=lambda d: axes[d] % len(shape))
    numbers, at, listed = [], {}, b""
    for s in steps:
        if s.what == TURN and id(s.matrix) not in at:
            at[id(s.matrix)] = len(numbers)
            numbers += s.matrix.flatten().tolist()
        first = at[id(s.matrix)] if s.what == TURN else 0
        curve = -1
        if s.shape is not None:
            curve = len(numbers)
            numbers += [len(s.shape), *itertools.chain(*s.shape)]
        axis = order.index(s.axis) if s.what == TURN else 0
        ints = s.what, axis, s.back, first, s.together, curve
        listed += struct.pack("6if", *map(int, ints), s.per)
    behind = struct.pack("3q", len(steps), len(numbers), mirrored(steps)) + listed
    behind += struct.pack(f"{len(numbers)}f", *numbers)
    behind += bytes(-len(behind) % 8)
    table = (ctypes.c_int64 * (len(rows) + len(behind) // 8))(*rows)
    ctypes.memmove(ctypes.addressof(table) + 8 * len(rows), behind, len(behind))
    room = getattr(lib, f"mrlang_{kind}_block_steps_room")
    return table if room(len(shape), table, 0) >= 0 else None


class _BlockListStep(Once):
    """A compiled list of steps on blocks with its derivative.  ``room``: the
    numbers that it works in, for a mean over every grid."""

    @staticmethod
    def covers(kind: str, rank: int, table: ctypes.Array) -> bool:
        """Whether a block and its gradient fit: on a card they need twice the room."""
        lib = block_steps_library(kind)
        return getattr(lib, f"mrlang_{kind}_block_steps_room")(rank, table, 1) >= 0

    @staticmethod
    def forward(ctx, x, t, table, room):
        lib = block_steps_library(x.device.type)
        return _StepOnBlocks.step(ctx, "block_steps", lib, x, t, table, *(room, room))

    @staticmethod
    def backward(ctx, g):
        return *_StepOnBlocks.back(ctx, g), None, None


def cosines(n: int) -> torch.Tensor:
    """The orthonormal discrete cosine transform (DCT-II) of ``n`` entries, a row for
    each coefficient."""
    at = torch.arange(n, dtype=torch.float64)
    rows = torch.cos(math.pi / n * at[:, None] * (at + 0.5)) * math.sqrt(2 / n)
    rows[0] = math.sqrt(1 / n)
    return rows


def block_threshold(
    x: torch.Tensor,
    t: float | torch.Tensor,
    block: Sequence[int],
    axes: Sequence[int],
    joint_axes: Sequence[int],
    matrices: Sequence[torch.Tensor],
    shrink: Callable,
) -> torch.Tensor:
    """What the compiled step on transformed blocks does, for one grid of blocks that
    divide ``x``, in PyTorch: for other precisions, forward mode and tests.
    ``shrink`` is ``soft_threshold``."""
    rank = x.dim()
    axes = [a % rank for a in axes]
    cut = []
    for a, n in enumerate(x.shape):
        cut += [n // (b := block[axes.index(a)]), b] if a in axes else [n]
    where = {a: a + 1 + sum(b < a for b in axes) for a in axes}  # inside the blocks
    c = x.reshape(cut)

    def turn(c, back: bool):
        for a, m in zip(axes, matrices, strict=True):
            m = m.to(c.device, c.dtype)
            c = torch.movedim(c, where[a], -1) @ (m if back else m.T)
            c = torch.movedim(c, -1, where[a])
        return c

    joint = tuple(a % rank + sum(b < a % rank for b in axes) for a in joint_axes)
    return turn(shrink(turn(c, False), t, joint), True).reshape(x.shape)


def _blockwise(function, x, t, block, axes, joint_axes) -> torch.Tensor:
    """``function(one, t)`` for every block of ``x``, whose sizes they divide, with the
    joint axes first and then those of the block."""
    rank = x.dim()
    axes = [a % rank for a in axes]
    joint = _joint(rank, axes, joint_axes)
    cut, where = [], []
    for a, n in enumerate(x.shape):
        where.append(len(cut) + (a in axes))
        cut += [n // (b := block[axes.index(a)]), b] if a in axes else [n]
    inside = [where[a] for a in (*joint, *axes)]
    order = [d for d in range(len(cut)) if d not in inside] + inside
    parts = x.reshape(cut).permute(order)
    whole, first = parts.shape, len(cut) - len(inside)
    # PyTorch takes a number of the processor for a card's array in most functions, not all.
    t = t.to(x.device) if isinstance(t, torch.Tensor) else x.real.new_tensor(t)
    run = torch.vmap(lambda one: function(one, t), chunk_size=_BLOCKS_AT_ONCE)
    out = run(parts.flatten(0, first - 1)).reshape(whole)
    return out.permute([order.index(d) for d in range(len(order))]).reshape(x.shape)


def low_rank_threshold(
    x: torch.Tensor,
    t: float,
    block: int | Sequence[int] = 8,
    axes: Sequence[int] = (-2, -1),
    joint_axes: Sequence[int] | None = None,
) -> torch.Tensor:
    """The proximal operator of the locally-low-rank prior: every block of
    ``block`` entries along each of ``axes``, as a matrix of ``joint_axes``
    (default: all the other axes) by voxels, has its singular values shrunk
    by ``t``.  Sizes must be divisible by ``block``.  Returns a new tensor.

    The shrinkage is applied through the eigenvectors of the smaller of
    ``M M^H`` and ``M^H M``, which is much cheaper than a singular value
    decomposition of ``M`` and never forms the larger set of vectors.  Blocks
    are taken a few hundred at a time, so the workspace does not grow with
    the image.  Small matrices go to a compiled module that needs none.
    """
    tracked = recorded(x, t)
    if t > 0 and not tracked:
        out = x.detach().clone()
        if _shrink_in_place(out, t, block, axes, joint_axes):
            return out
        del out
    mats, back = _blocks(x, block, axes, joint_axes)
    if t <= 0:
        return back(mats)
    parts = mats.reshape(-1, *mats.shape[-2:]).split(_BLOCKS_AT_ONCE)
    if tracked:
        limit = t if isinstance(t, torch.Tensor) else x.real.new_tensor(t)
        return back(torch.cat([_SpectralShrink.apply(p, limit) for p in parts]))
    if mats.data_ptr() == x.data_ptr():  # cut without a copy
        return back(torch.cat([_shrink(p, t) for p in parts]))
    for p in parts:  # in the storage of the cut blocks
        p.copy_(_shrink(p, t))
    return back(mats)


def singular_values(
    x: torch.Tensor,
    block: int | Sequence[int] = 8,
    axes: Sequence[int] = (-2, -1),
    joint_axes: Sequence[int] | None = None,
) -> torch.Tensor:
    """The singular values of every block, as ``low_rank_threshold`` cuts them."""
    return torch.linalg.svdvals(_blocks(x, block, axes, joint_axes)[0])
