"""Rigid motion: a grid turned and shifted, and SENSE with a pose per shot.

Ported from bartorch: the five Fourier shears of ``linop/_rigid.py``, the
encodings with coils that stay (``tools/_motion/_shots.py``, ``ShotSense``) and
with coils that move with the object (``rigid_encoding``), and their
conventions.  The passes are kernels that the compiler writes (``turning``), and so is
what reads the lines of a shot on a processor (``_line_product``); on a card that is
runtime/shots.h, which says what differs.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import math
import os
import time
import weakref
from collections.abc import Sequence
from contextlib import nullcontext

import torch
import torch.autograd.forward_ad as fwAD

from . import _apply, _lattice, _runtime
from ._autograd import constant, recorded, tracked
from ._coils import (
    CoilKernels,
    KernelMaps,
    Made,
    _resize_centre,
    _synthesis,
    coils_of,
    kernels_to_maps,
    read_maps,
)
from ._lattice import Fold
from ._linop import (
    _DERIVED,
    FFT,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Ramp,
    _tensor_type,
    form,
)
from ._nlop import NonlinearOperator
from ._nufft import NUFFT
from ._sampled import Lines, Sampled
from ._stream import available

#: The axis of ``(x, y, z)`` each shear moves the grid along, in the order they
#: act.  ``z`` comes once: a slab thin along it is sheared across its partitions
#: once.  (bartorch, linop/_rigid.py; so are the entries each shear has free.)
SHEAR_AXES = (0, 1, 2, 1, 0)
_FREE = ((1, 2), (2,), (0, 1), (0, 2), (1, 2))
_PLACES = [(j, c) for j, free in enumerate(_FREE) for c in free]
_LAST = {axis: at for at, axis in enumerate(SHEAR_AXES)}

SPLIT_STEPS, SPLIT_TOLERANCE = 50, 1e-13

#: A pass that moves no voxel by more than this is left out.
STILL = 1e-9

#: Residues and pieces of a folded line together, at most: runtime/cuda/shots.cu.
MOST_FOLDED = 36

FORWARD, ADJOINT, TANGENT, GRADIENT = range(4)
READ, SPREAD, NORMAL = range(3)


# --- a rotation as shears ---------------------------------------------------------


def _matrices(theta: torch.Tensor) -> list[torch.Tensor]:
    """The five shears ``I + e_a u^T`` of coefficients ``(..., 9)``."""
    lead, out = theta.shape[:-1], []
    for j, axis in enumerate(SHEAR_AXES):
        rows = [theta.new_zeros((*lead, 3)) for _ in range(3)]
        row = [theta.new_zeros(lead)] * 3
        for i, (shear, column) in enumerate(_PLACES):
            if shear == j:
                row[column] = theta[..., i]
        rows[axis] = torch.stack(row, -1)
        out.append(torch.eye(3, dtype=theta.dtype) + torch.stack(rows, -2))
    return out


def _product(shears: list[torch.Tensor]) -> torch.Tensor:
    out = shears[0]
    for shear in shears[1:]:
        out = shear @ out
    return out


def _split(rotation: torch.Tensor) -> torch.Tensor:
    """bartorch's ``split_rotation``: the nine coefficients ``(..., 9)`` of the
    shears whose product is ``rotation``, by Gauss-Newton steps of least norm from
    Paeth's split of the skew part.  Its
    derivatives, two of them, are those of two more steps."""
    given, rotation = rotation, constant(rotation)
    if not given.numel():
        return given.new_zeros((*given.shape[:-2], 9))
    with torch.no_grad():
        eye = torch.eye(3, dtype=torch.float64)
        off = (rotation.mT @ rotation - eye).abs().amax()
        if off > 1e-9 or torch.linalg.det(rotation).min() < 0:
            raise ValueError(f"not a rotation matrix: {rotation.tolist()}")
        left, _, right = torch.linalg.svd(rotation)
        rotation = left @ right
        w = [
            (rotation[..., b, a] - rotation[..., a, b]) / 2
            for a, b in ((1, 2), (2, 0), (0, 1))
        ]
        half = [v / 2 for v in w]
        theta = torch.stack(
            [-half[2], half[1], -half[0], -w[1], w[0], w[2]]
            + [-half[0], -half[2], half[1]],
            -1,
        )
        for _ in range(SPLIT_STEPS):
            shears = _matrices(theta)
            error = _product(shears) - rotation
            columns = []
            for shear, column in _PLACES:
                before, after = eye, eye
                for m in shears[:shear]:
                    before = m @ before
                for m in shears[shear + 1 :]:
                    after = m @ after
                axis = SHEAR_AXES[shear]
                one = after.expand_as(rotation)[..., :, axis, None] * (
                    before.expand_as(rotation)[..., column, None, :]
                )
                columns.append(one.flatten(-2))
            back = torch.linalg.pinv(torch.stack(columns, -1))
            if float(error.abs().max()) <= SPLIT_TOLERANCE:
                break
            theta = theta - (back @ error.flatten(-2)[..., None])[..., 0]
        else:
            raise ValueError(
                f"the shears of a rotation did not settle in {SPLIT_STEPS} steps, "
                f"as for a half turn: {given.tolist()}"
            )
    if tracked(given):  # forward mode goes on without the gradient's
        # The first step has the first derivative, the second the second one.
        for _ in range(2):
            error = _product(_matrices(theta)) - given
            error = error - constant(error)
            theta = theta - (back @ error.flatten(-2)[..., None])[..., 0]
    return theta


def shear_passes(rotations, shifts, grid, voxel_size) -> torch.Tensor:
    """``(..., 5, 3)`` numbers in voxels: along ``SHEAR_AXES[j]``, pass ``j``
    moves a line by ``lo n_lo + hi n_hi + moved`` (``mri.ramp``).
    Differentiable in ``rotations`` ``(..., 3, 3)`` and ``shifts`` ``(..., 3)``."""
    size = torch.tensor([float(v) for v in reversed(voxel_size)], dtype=torch.float64)
    shears = _matrices(_split(rotations))
    # The last shear along each axis takes the move along it, and those after it
    # carry it on: a unit triangular system.
    after = [torch.eye(3, dtype=torch.float64).expand(rotations.shape)]
    for shear in reversed(shears[1:]):
        after.insert(0, after[0] @ shear)
    columns = torch.stack([after[_LAST[axis]][..., :, axis] for axis in range(3)], -1)
    moves = torch.linalg.solve(columns, shifts[..., None])[..., 0]
    out = []
    for j, axis in enumerate(SHEAR_AXES):
        lo, hi = (other for other in range(3) if other != axis)
        row = shears[j][..., axis, :]
        moved = moves[..., axis] / size[axis] if _LAST[axis] == j else 0 * moves[..., 0]
        slopes = [row[..., o] * size[o] / size[axis] for o in (lo, hi)]
        out.append(torch.stack([*slopes, moved], -1))
    return torch.stack(out, -2)


def _poses(count: int, rotations, shifts) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotations and shifts in double precision on the host, where they are split."""
    turn = torch.eye(3, dtype=torch.float64).expand(count, 3, 3)
    move = torch.zeros((count, 3), dtype=torch.float64)
    if rotations is not None:
        turn = torch.as_tensor(rotations).to("cpu", torch.float64)
        turn = _rounded(turn.reshape(count, 3, 3))
    if shifts is not None:
        move = torch.as_tensor(shifts).to("cpu", torch.float64).reshape(count, 3)
    return turn, move


def _rounded(turn: torch.Tensor) -> torch.Tensor:
    """Rotations in single precision are off by its rounding: the nearest ones."""
    with torch.no_grad():
        plain = constant(turn)
        off = (
            (plain.mT @ plain - torch.eye(3, dtype=torch.float64)).abs().amax((-2, -1))
        )
        if not bool(((off > 1e-9) & (off < 1e-5)).any()):
            return turn
        left, _, right = torch.linalg.svd(plain)
        change = left @ right - plain
    return turn + change


# --- the compiled passes ----------------------------------------------------------


_PTR, _INT = ctypes.c_void_p, ctypes.c_int64


class _Table(ctypes.Structure):
    _fields_ = [(n, _PTR) for n in ("start", "column", "value")]


class _Read(ctypes.Structure):
    """``Read`` of runtime/shots.h."""

    _fields_ = [
        *[(n, _PTR) for n in ("maps", "image", "lines", "fold", "small", "residue")],
        *[(n, _PTR) for n in ("row", "partition")],
        ("across", _Table),
        ("kind", _PTR),
        ("along", _Table),
        *[(n, _PTR) for n in ("group", "member", "place", "first", "line", "room")],
        *[(n, _INT) for n in ("coils", "nz", "ny", "nx", "count", "rows")],
        *[(n, _INT) for n in ("residues", "g", "groups", "way", "space")],
        *[(n, _PTR) for n in ("kernels", "onto_x", "onto_y", "scale")],
        *[(n, _INT) for n in ("my", "mx")],
        *[(n, _PTR) for n in ("deep_fold", "deep_small", "deep_residue")],
        *[(n, _PTR) for n in ("deep_first", "meet", "meets", "pair")],
        *[(n, _INT) for n in ("places", "deep_residues", "deep_g")],
        ("small_first", _PTR),
    ]


def _at(t):
    return None if t is None else t.data_ptr()


def _entry(device: torch.device):
    """The module's entry for a card."""
    from ._runtime import card_hint, runtime, shots_library

    kind = device.type
    lib = shots_library(kind)
    if lib is None:
        raise RuntimeError(
            f"the mrlang module for the lines of shots on {kind} is missing"
            f"{card_hint(kind)} "
            "(in a source checkout, run tools/build_modules.py --only shots)"
        )
    return _on_card(lib.mrlang_cuda_shots, runtime("cuda").mrlang_cuda_last_error)


def _on_card(entry, last_error):
    def run(*given):
        error = entry(*given, None)  # on the default stream, as the transforms
        said = last_error().decode()
        if said:
            raise RuntimeError(f"mrlang CUDA kernel failed: {said}")
        return error

    return run


def _call(device: torch.device, read: _Read, room: int) -> None:
    """``room``: how many complex numbers a card's kernels work in."""
    run = _entry(device)
    if room:
        held = torch.empty(room, dtype=torch.complex64, device=device)
        read.room = held.data_ptr()
    if run(ctypes.byref(read)):
        raise RuntimeError("the card refused the lines of a shot")


def _with_tables(device: torch.device) -> bool:
    """Whether the lines of a shot are read by runtime/shots.h and its tables."""
    # Timed against the kernels of the compiler on the A40 before they go.
    asked = os.environ.get("MRLANG_SHOTS_BY_HAND")
    return device.type == "cuda" and asked not in ("0", "lines")


def _line_product(C, scale, at, weights, across):
    """The lines ``at`` of the maps ``C`` as one product, for its kernel
    (runtime/cuda/lines/lined.cuh): along ``x`` they are still positions.  ``across``:
    a matrix over the partitions in place of the transform there."""
    F = FFT(C.oshape, axes=(1, 2) if across is None else (2,), centred=False)
    kept = F if across is None else Mix(across, F.oshape, axis=1) @ F
    A = Lines(at, weights, kept.oshape) @ kept @ C
    return A if scale is None else A @ Diagonal(scale, C.ishape)


@functools.cache
def _product_kernel(text: str, kind: str):
    make = _runtime._line_kernel if kind == "cuda" else _runtime._panel_kernel
    return make(text, None)


def _written(A: LinearOperator, x: torch.Tensor, out: torch.Tensor) -> bool:
    """``A x`` written to where ``out`` lies, by the kernel the compiler wrote for
    ``A``; False where there is none, or it does not take a length."""
    text, weights = form(A, device=x.device.type)
    run = _product_kernel(text, x.device.type)
    if run is None:
        return False
    args = []
    for t in (x, *weights, out):
        args += _placed(t.data_ptr(), t.shape, t.stride())
    return bool(run(*(ctypes.c_int64(v) for v in args), instead=False))


class _DualRamp(Ramp):
    """``Ramp`` for pairs ``(2, z, y, x)``, an image and its change where the numbers
    change by ``by``; or with ``gathers`` for two images whose product is
    differentiated by the numbers, the derivatives added to ``by`` (``mri.dual_ramp``).
    """

    def __init__(self, shape, numbers, by, axis: int, gathers: bool) -> None:
        super().__init__(shape, numbers, axis)
        self.by, self.gathers = by, gathers

    def _emit(self, e) -> str:
        t = _tensor_type(1, torch.float64)
        given = f"{e.weight(self.numbers, t)}, {e.weight(self.by, t)}"
        gathers = ", gathers" if self.gathers else ""
        return e.emit(
            f"mri.dual_ramp {given} {{axis = {self.axis} : i64{gathers}}} "
            f": {t}, {t} as {self.type}"
        )


class _Row(Multiply):
    """A number for each of several images."""

    def __init__(self, weights: torch.Tensor, ishape) -> None:
        self._shared = tuple(range(1, weights.dim()))
        super().__init__(weights, ishape)


def turning(what: int, images: bool) -> LinearOperator:
    """The passes as one product, for its kernel: any numbers, any sizes, any poses.
    ``images``: with a row of a basis and a phase between the volume and the images
    ``([K,] [2,] z, y, x)``, in front of it, or behind it on the way back."""
    grid = (2, 2, 2) if what in (FORWARD, ADJOINT) else (2, 2, 2, 2)
    T, lead = None, len(grid) - 3
    for axis in SHEAR_AXES:
        numbers, along = torch.zeros(3, dtype=torch.float64), lead + 2 - axis
        ramp = Ramp(grid, numbers, along)
        if lead:
            by = torch.zeros(3, dtype=torch.float64)
            ramp = _DualRamp(grid, numbers, by, along, what == GRADIENT)
        F = FFT(grid, axes=(along,), centred=False)
        leg = F.H @ ramp @ F
        T = leg if T is None else leg @ T
    if not images:
        return T
    phase = Multiply(torch.ones(2, 2, 2, dtype=torch.complex64), grid)
    row = torch.ones(2, *[1] * len(grid), dtype=torch.complex64)
    E = phase @ _Row(row, grid).H
    return E.H @ T if what in (ADJOINT, GRADIENT) else T @ E


def _named(op: LinearOperator, weights: list) -> list:
    """What each of a kernel's weights stands for: the numbers of a pass or their
    change, the phase, the row of the basis."""
    ramps = [f for f in reversed(op._factors()) if isinstance(f, Ramp)]  # as they act
    order = {id(f.numbers): ("numbers", j) for j, f in enumerate(ramps)}
    order |= {id(f.by): ("by", j) for j, f in enumerate(ramps) if hasattr(f, "by")}
    return [order.get(id(w), ("row" if w.dim() > 3 else "phase", 0)) for w in weights]


@functools.cache
def _kernel(what: int, images: bool, kind: str):
    """The kernel that the compiler writes for them (runtime/cuda/lines/turns.cuh), and
    where among its arguments the numbers, their change, the phase and the row are;
    None where there is none."""
    op = turning(what, images)
    text, weights = form(op, device=kind)
    make = _runtime._line_kernel if kind == "cuda" else _runtime._panel_kernel
    run = make(text, None)
    return None if run is None else (run, _named(op, weights))


def _placed(at: int | None, shape, strides) -> list[int]:
    """An array as a kernel is handed it."""
    return [at or 0, at or 0, 0, *shape, *strides]


def _stacked(at, grid, K: int | None, pair: tuple | None = None) -> list[int]:
    """Volumes ``([K,] [2,] z, y, x)`` that lie one after the other; the two of a pair
    anywhere (``pair``: the address of the second, or None where only one is)."""
    nz, ny, nx = grid
    shape, strides = [nz, ny, nx], [ny * nx, nx, 1]
    if pair is not None:
        there = pair[0] is not None
        shape.insert(0, 1 + there)
        strides.insert(0, (pair[0] - at) // 8 if there else 0)
    if K is not None:
        shape.insert(0, K)
        strides.insert(0, nz * ny * nx)
    return _placed(at, shape, strides)


def _turned(
    numbers: torch.Tensor,  # (5, 3) in the order the passes act, where the images are
    grid,
    what: int,
    work: Sequence[torch.Tensor],
    load: Sequence[torch.Tensor | None] = (),
    add: Sequence[torch.Tensor | None] = (),
    basis: torch.Tensor | None = None,
    phase: torch.Tensor | None = None,
    by: torch.Tensor | None = None,
) -> bool:
    """The passes over one volume, or over two, by the compiler's kernel; False where
    there is none, or it does not take a length, and nothing was done.

    ``work``: the volumes, moved in place.  ``load``: images they start from;
    ``add``: images that the result is added to instead.  Of two, ``load`` may lack the
    second, which is zero, and ``add`` the first, which is then lost.  ``basis``
    ``(K)`` and ``phase`` lie between these images and the volumes.  ``by``: how the
    numbers change, or where the derivatives by them are added, ``(5, 3)`` both."""
    device, two = work[0].device, len(work) == 2
    ends = load if what in (FORWARD, TANGENT) else add
    images = any(v is not None for v in ends)
    dressed = images and (basis is not None or phase is not None)
    found = _kernel(what, dressed, device.type)
    if found is None:
        return False
    run, named = found
    at = [v.data_ptr() for v in work]
    far = [None if v is None else v.data_ptr() for v in ends]
    volume = _stacked(at[0], grid, None, (at[1],) if two else None)
    other = volume
    if images:
        K = (1 if basis is None else basis.numel()) if dressed else None
        if not two:
            other = _stacked(far[0], grid, K)
        elif what == TANGENT:
            other = _stacked(far[0], grid, K, (far[1],))
        else:
            other = _stacked(far[1], grid, K, (None,))
    weights = []
    one = torch.ones(1, dtype=torch.complex64, device=device)
    row = one if basis is None else basis.conj().resolve_conj()
    for name, j in named:
        if name in ("numbers", "by"):
            t = numbers if name == "numbers" else by
            weights += _placed(t.data_ptr() + 24 * j, [3], [1])
        elif name == "phase":
            weights += _placed(_at(phase), grid, [grid[1] * grid[2], grid[2], 1])
        else:
            ones = [1] * (3 + two)
            weights += _placed(row.data_ptr(), [row.numel(), *ones], [1, *ones])
    back = what in (ADJOINT, GRADIENT)
    args = [*volume, *weights, *other] if back else [*other, *weights, *volume]
    args = [ctypes.c_int64(v) for v in args]
    adds = _runtime.adding(device, spend=True) if back and images else nullcontext()
    with adds:
        return bool(run(*args, instead=False))


def _backwards(passes: torch.Tensor) -> torch.Tensor:
    """The numbers of the inverse, whose passes act in the same order of axes."""
    return -passes.flip(-2)


def _move(numbers: torch.Tensor, grid, what: int, work, **more) -> None:
    """``_turned``, or where no kernel takes the product (a length with a prime factor
    above 31 on a card) the same step by step, with arrays for every step."""
    if not _turned(numbers, grid, what, work, **more):
        _stepped(numbers, what, work, **more)


def _stepped(
    numbers, what: int, work, load=(), add=(), basis=None, phase=None, by=None
) -> None:
    def seen(images):
        if images is None:
            return torch.zeros_like(work[0])
        x = images if basis is None else torch.tensordot(basis, images, 1)
        return x if phase is None else phase * x

    if what in (FORWARD, TANGENT):
        x = [seen(v) for v in load] if load else list(work)
        if what == TANGENT:  # d(w a) = w (d a) + (d w) a, a pass after the other
            a, b = x
            for j in range(5):
                dim, f, across, w = _ramps(numbers, j, a)
                rate = _across(by[j], across)
                a, b = (torch.fft.fft(v, dim=dim) for v in (a, b))
                b = b + (-2j * math.pi * f * rate).to(b) * a
                a, b = (torch.fft.ifft(w * v, dim=dim) for v in (a, b))
            x = [a, b]
        else:
            x = [_moved(x[0], numbers, False)]
    elif what == ADJOINT:
        x = [_moved(work[0], numbers, False)]
    else:
        there = _backwards(numbers)
        back, sums = _back(*work, there)
        by += sums.flip(0)
        x = [_moved(work[0], numbers, False), back]
    if not any(v is not None for v in add):
        for to, v in zip(work, x, strict=True):
            to.copy_(v)
        return
    for to, v in zip(add, x, strict=True):
        if to is not None:
            _onto(to, v, basis, phase)


def _onto(out: torch.Tensor, v: torch.Tensor, basis, phase) -> None:
    """A volume, which may be written over, added to the images it is made of."""
    if phase is not None:
        v = v.mul_(phase.conj())
    if basis is None:
        out += v
        return
    for to, b in zip(out, basis.tolist(), strict=True):
        to.add_(v, alpha=b.conjugate())


# --- one pose ---------------------------------------------------------------------


class RigidTransform(LinearOperator):
    r"""A grid turned about its centre and shifted, by Fourier shears.

    ``(T x)(r) = x(R^T (r - d))``, with ``r`` the position of a voxel from the
    centre of the grid.  The rotation is five shears along the axes, each a
    phase on the spectrum of every line, so the transform is unitary and
    circular: ``T.H`` is its inverse and ``T.N`` the identity.  Differentiable
    in ``rotation`` and ``shift`` as well.

    Parameters
    ----------
    shape : ``(..., z, y, x)``
        The last three axes are moved, every volume of the leading ones alike.
    voxel_size : ``(z, y, x)``
        In the unit of ``shift``.
    rotation : ``(3, 3)``, optional
        Acting on ``(x, y, z)`` column vectors.  A half turn has no such shears.
    shift : ``(3,)``, optional
        ``(x, y, z)``.
    """

    _native = True
    _into = True
    _label = "Fourier shears, in place"

    def __init__(self, shape, voxel_size, rotation=None, shift=None) -> None:
        self.ishape = self.oshape = tuple(int(n) for n in shape)
        if len(self.ishape) < 3:
            raise ValueError(f"a (..., z, y, x) grid is moved, not {self.ishape}")
        turn, move = _poses(1, rotation, shift)
        passes = shear_passes(turn, move, self.ishape[-3:], voxel_size)
        self._passes = constant(passes)[0]
        if recorded(passes):
            self._live = passes
        self.adjoint = False

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _normal(self) -> LinearOperator:
        from ._algebra import Identity

        return Identity(self.ishape)

    def _unitary(self):
        this = (RigidTransform, self.ishape, id(self._passes))
        return (*this, self.adjoint), (*this, not self.adjoint), True, True

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        out = torch.empty_like(x) if out is None else out
        grid = self.ishape[-3:]
        flat = x.reshape(-1, *grid), out.reshape(-1, *grid)
        numbers = _backwards(self._passes) if self.adjoint else self._passes
        numbers = numbers.contiguous().to(x.device)
        for a, b in zip(*flat, strict=True):
            _move(numbers, grid, FORWARD, [b], load=[a])
        return out

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        return _Moved.apply(x, self._live, self, self.adjoint)

    def _name(self) -> str:
        return "RigidTransform" + (".H" if self.adjoint else "")


# A gradient that is differentiated itself is worked out by recorded steps: what
# the kernels do, in torch, with arrays for every step.  `once_differentiable` is no
# help: its error hangs beside the graph, so torch.autograd.grad goes past it, and
# what it stood for is missing without a word.


def _across(numbers: torch.Tensor, places) -> torch.Tensor:
    """What the numbers of a pass give for every line."""
    lo, hi = places
    return numbers[0] * lo + numbers[1] * hi + numbers[2]


def _ramps(passes: torch.Tensor, j: int, like: torch.Tensor):
    """The axis of pass ``j``, its frequencies and the places along the other two
    axes (``mri.ramp``)."""
    axis, shape = SHEAR_AXES[j], like.shape[-3:]
    along = []
    for a in range(3):
        n = shape[2 - a]
        places = torch.arange(n, dtype=torch.float64, device=like.device) - n // 2
        if a == axis:
            places = torch.fft.fftfreq(n, dtype=torch.float64, device=like.device)
        along.append(places.view([-1 if d == 2 - a else 1 for d in range(3)]))
    lo, hi = (along[a] for a in range(3) if a != axis)
    lines = _across(passes[j], (lo, hi))
    phase = torch.polar(torch.ones_like(lines), -2 * math.pi * lines * along[axis])
    return -1 - axis, along[axis], (lo, hi), phase.to(like)


def _moved(x: torch.Tensor, passes: torch.Tensor, adjoint: bool) -> torch.Tensor:
    """``T x`` or ``T^H x``, recorded."""
    passes = passes.to(x.device)
    for j in reversed(range(5)) if adjoint else range(5):
        dim, _, _, phase = _ramps(passes, j, x)
        phase = phase.conj() if adjoint else phase
        x = torch.fft.ifft(torch.fft.fft(x, dim=dim) * phase, dim=dim)
    return x


def _back(moved, other, passes) -> tuple[torch.Tensor, torch.Tensor]:
    """``GRADIENT``, recorded: from ``(T x, v)`` to ``T^H v`` and the derivatives of
    ``Re <T x, v>`` by the numbers of every pass."""
    where, passes = passes.device, passes.to(moved.device)
    found = [None] * 5
    for j in reversed(range(5)):
        dim, f, (lo, hi), phase = _ramps(passes, j, moved)
        a, b = (torch.fft.fft(v, dim=dim) for v in (moved, other))
        # Re (conj(b) times -2 pi i f a)
        by = (b.real * a.imag - b.imag * a.real).to(f) * f
        by = 2 * math.pi / moved.shape[dim] * by.sum(dim, keepdim=True)
        found[j] = torch.stack([(by * lo).sum(), (by * hi).sum(), by.sum()])
        moved, other = (torch.fft.ifft(v * phase.conj(), dim=dim) for v in (a, b))
    return other, torch.stack(found).to(where)


class _Moved(torch.autograd.Function):
    """``T x`` or ``T^H x``, differentiable in the passes of ``T`` too."""

    @staticmethod
    def forward(ctx, x, live, op, adjoint):
        ctx.op, ctx.adjoint, ctx.device = op, adjoint, live.device
        ctx.set_materialize_grads(False)
        y = op._apply_native(x.resolve_conj().contiguous())
        ctx.save_for_backward(x if adjoint else y, live)  # the moved volumes
        ctx.save_for_forward(x)
        return y

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None, None
        op, grid = ctx.op, ctx.op.ishape[-3:]
        g, (kept, live) = g.resolve_conj().contiguous(), ctx.saved_tensors
        if recorded(g, kept, live):
            if ctx.adjoint:
                back = _moved(g, live[0], False)
                return back, _back(back, kept, live[0])[1][None], None, None
            back, found = _back(kept, g, live[0])
            return back, found[None], None, None
        back, kept = None, kept.resolve_conj().clone()
        if ctx.adjoint:
            # Re <T^H v, g> = Re <v, T g>: the same derivative with g in x's place.
            back = op._turned()._apply_native(g)
        moved, other = (back.clone(), kept) if ctx.adjoint else (kept, g.clone())
        numbers = _backwards(op._passes).to(moved.device)
        total = torch.zeros_like(numbers)
        for pair in zip(*(t.reshape(-1, *grid) for t in (moved, other)), strict=True):
            _move(numbers, grid, GRADIENT, pair, by=total)
        out = back if ctx.adjoint else other
        return out, total.flip(0)[None].to(ctx.device), None, None

    @staticmethod
    def jvp(ctx, dx, dlive, *_):
        op, grid, (x,) = ctx.op, ctx.op.ishape[-3:], ctx.saved_tensors
        rates = torch.zeros_like(op._passes) if dlive is None else dlive[0]
        given = op._passes, rates.to(op._passes)
        given = map(_backwards, given) if ctx.adjoint else given
        numbers, rates = (v.contiguous().to(x.device) for v in given)
        a = x.resolve_conj().clone()
        b = torch.zeros_like(a) if dx is None else dx.resolve_conj().clone()
        for u, v in zip(*(t.reshape(-1, *grid) for t in (a, b)), strict=True):
            _move(numbers, grid, TANGENT, [u, v], by=rates)
        return b


# --- the lines of a shot ----------------------------------------------------------


def _phases(k: torch.Tensor, r: torch.Tensor, n: int) -> torch.Tensor:
    """``exp(-2 pi i k r / n)`` for whole ``k`` and ``r``: whole turns are dropped in
    integers, so the phase is exact for any size (bartorch's ``_row_transform``)."""
    turns = torch.remainder(k[:, None] * r[None, :], n).to(torch.float64) / n
    return torch.polar(torch.ones_like(turns), -2 * math.pi * turns)


def _folding(rows: torch.Tensor, n: int, finer: int = 1) -> int:
    """How many pieces to fold a line of ``n`` into before the transform onto
    ``rows``: every residue that occurs costs a sum over the line, and every row
    one over a piece.  Pieces and residues have to fit a card's shared memory.
    ``rows`` are in steps of ``1 / finer`` of a row."""

    def cost(g):
        residues = len(torch.unique(rows % (g * finer)))
        if g > 1 and residues + g > MOST_FOLDED:
            return math.inf
        return residues * n + len(rows) * (n // g)

    return min((g for g in range(1, n + 1) if n % g == 0), key=cost)


def _sparse(matrix: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Start, column and value of what is not rounding in ``(rows, columns)``."""
    size = matrix.abs()
    on = size > 1e-9 * max(float(size.max()), 1e-30) if matrix.numel() else size > 0
    start = torch.zeros(len(matrix) + 1, dtype=torch.int32)
    start[1:] = on.sum(1).cumsum(0)
    return start, on.nonzero()[:, 1].to(torch.int32), matrix[on].to(torch.complex64)


def _coupled(along: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The sets of partitions which matrices ``(kinds, z, z)`` couple."""
    joined = (along.abs() > 0).any(0)
    joined = joined | joined.T
    left, groups = list(range(len(joined))), []
    while left:
        group, new = set(), {left[0]}
        while new:
            group |= new
            new = {int(j) for i in new for j in joined[i].nonzero()[:, 0]} - group
        # A partition that nothing reads stays: its part of the answer is zero.
        groups.append(sorted(group))
        left = [z for z in left if z not in group]
    start = torch.tensor([0, *(len(g) for g in groups)]).cumsum(0)
    member = torch.tensor([z for g in groups for z in g])
    return start.to(torch.int32), member.to(torch.int32)


def _starts(of: torch.Tensor, n: int) -> torch.Tensor:
    """Where each of ``n`` stretches starts, and the last ends, once sorted."""
    start = torch.zeros(n + 1, dtype=torch.int64)
    start[1:] = torch.bincount(of, minlength=n).cumsum(0)
    return start


def _spectrum(k: torch.Tensor, ny: int, my: int, wide: int) -> dict:
    """Where rows ``k`` meet the image's spectrum along y, for coils as ``my``
    frequencies of a grid of ``wide``: a coil's row is the sum over its
    frequencies ``f`` of that times the image's spectrum at ``k - f``.  So the
    image is transformed once, onto these places, whatever the coils."""
    finest = math.lcm(ny, wide)
    finer, f = finest // ny, torch.arange(my) - my // 2
    q = (k[:, None] * finer - f * (finest // wide)) % finest
    q, meet = torch.unique(q, return_inverse=True)
    g = _folding(q, ny, finer)
    residues, residue = torch.unique(q % (g * finer), return_inverse=True)
    order = torch.argsort(residue, stable=True)  # as the rows of a shot are
    back = torch.empty_like(order)
    back[order] = torch.arange(len(order))
    q, residue, meet = q[order], residue[order], back[meet]
    meets = _starts(meet.reshape(-1), len(q))
    pair = torch.argsort(meet.reshape(-1), stable=True)
    near = torch.arange(ny // g) - ny // 2
    small = _phases(q, near, finest) / math.sqrt(ny * wide)
    return {
        "deep_fold": _phases(residues, torch.arange(g), g * finer).to(torch.complex64),
        "deep_small": small.to(torch.complex64),
        "deep_residue": residue.to(torch.int32),
        "deep_first": _starts(residue, len(residues)).to(torch.int32),
        "meet": meet.to(torch.int32).contiguous(),
        "meets": meets.to(torch.int32),
        "pair": ((pair // my) * 65536 + pair % my).to(torch.int32),
        "deep_g": g,
    }


def _pattern(lines, grid, weights) -> torch.Tensor:
    """The lines of a shot as a mask ``(z, y, 1)``, whose square weighs them."""
    nz, ny, _ = grid
    power = torch.ones(len(lines), dtype=torch.float64)
    if weights is not None:
        power = weights.abs().to(torch.float64) ** 2
    seen = torch.zeros(nz * ny, dtype=torch.float64)
    seen.index_add_(0, lines[:, 0] * ny + lines[:, 1], power)
    return seen.sqrt().float().reshape(nz, ny, 1)


def _uncentred(lines, across, grid, weights, plain: bool) -> tuple:
    """The lines ``(count, 2)`` for transforms without a centre: their places in the
    grid, a weight for each, and the matrix over the partitions, which is ``across``
    or, for the transform there (``plain``), None."""
    p, y = lines[:, 0], lines[:, 1]
    nz, ny, _ = grid
    ky = (y - ny // 2) % ny
    turn = (ky * (ny // 2) % ny).double() / ny
    if plain:
        p = (p - nz // 2) % nz
        turn = turn + (p * (nz // 2) % nz).double() / nz
    w = torch.polar(torch.ones_like(turn), 2 * math.pi * turn)
    if weights is not None:
        w = w * weights
    across = None if plain else across.to(torch.complex64).contiguous()
    return (p * ny + ky).to(torch.int32), w.to(torch.complex64), across


def _shot_tables(lines, across, ny, weights, kernel=None) -> dict:
    """What reading the lines ``(count, 2)``, partition and phase encode, takes.

    ``across`` is ``(partitions, z)``; ``weights`` ``(count)`` or None; ``kernel``
    the frequencies along y of maps kept as kernels and the grid they are of."""
    partition, y = lines[:, 0], lines[:, 1]
    rows, row = torch.unique(y, return_inverse=True)
    k = rows - ny // 2
    g = _folding(k, ny)
    residues, residue = torch.unique(k % g, return_inverse=True)
    # Rows of one residue one after the other.
    order = torch.argsort(residue, stable=True)
    back = torch.empty_like(order)
    back[order] = torch.arange(len(order))
    k, residue, row = k[order], residue[order], back[row]
    pieces = torch.arange(g)
    nz = across.shape[1]
    power = torch.ones(len(lines), dtype=torch.float64)
    if weights is not None:
        power = weights.abs().to(torch.float64) ** 2
    # Rows that read the same partitions share the matrix of the normal.
    kinds: dict = {}
    kind = []
    matrices = []
    for j in range(len(k)):
        of = (row == j).nonzero()[:, 0]
        of = of[torch.argsort(partition[of], stable=True)]
        key = tuple(partition[of].tolist()), tuple(power[of].tolist())
        if key not in kinds:
            kinds[key] = len(kinds)
            E = across[partition[of]]
            matrices.append(E.mH @ (power[of, None] * E))
        kind.append(kinds[key])
    along = torch.stack(matrices) if matrices else across.new_zeros((1, nz, nz))
    along[along.abs() <= 1e-9 * along.abs().max()] = 0
    group, member = _coupled(along)
    by_row = torch.argsort(row, stable=True)
    first = _starts(row, len(k))
    near = torch.arange(ny // g) - ny // 2
    return {
        "fold": _phases(residues, pieces, g).to(torch.complex64),
        "small": (_phases(k, near, ny) / math.sqrt(ny)).to(torch.complex64),
        **{
            name: v.to(torch.int32)
            for name, v in (
                *(("residue", residue), ("row", row), ("partition", partition)),
                *(("kind", torch.tensor(kind)), ("first", first), ("line", by_row)),
                ("place", torch.argsort(member)),
                ("small_first", _starts(residue, len(residues))),
            )
        },
        "along": _sparse(along.reshape(-1, nz)),
        "group": group,
        "member": member,
        "g": g,
        **({} if kernel is None else _spectrum(k, ny, *kernel)),
    }


def _moved_to(device, name: str, v):
    if name in ("group", "pattern", "uncentred"):  # read by the host
        return v
    if isinstance(v, tuple):
        return tuple(_moved_to(device, "", t) for t in v)
    return v.to(device) if isinstance(v, torch.Tensor) else v


def _kernel_along_y(maps) -> tuple[int, int] | None:
    """The frequencies that maps kept as kernels have along y, and of what grid."""
    if not isinstance(maps, KernelMaps):
        return None
    ny = maps.shape[2]
    wide = max(ny, round(maps.oversampling * ny))
    return min(maps.kernels.shape[2], wide), wide


def _made_in_tiles(maps) -> tuple:
    """For maps kept as k-space kernels: the kernels taken to the partitions
    ``(coils, z, my, mx)``, still small, the transforms onto x and y and the
    scale (``Read`` of runtime/shots.h)."""
    if not isinstance(maps, KernelMaps):
        return None, None, None, None
    kernels, across = maps.kernels, []
    for axis, n in enumerate(maps.shape[1:], 1):
        wide = max(n, round(maps.oversampling * n))
        m = min(kernels.shape[axis], wide)
        kernels = _resize_centre(kernels, axis, m)
        given = m, n, torch.complex64, maps.device, maps.oversampling
        across.append(_synthesis(*given))
    coils, _, my, mx = kernels.shape
    onto_z, onto_y, onto_x = across
    kernels = (onto_z @ kernels.reshape(coils, -1, my * mx)).reshape(coils, -1, my, mx)
    return kernels.contiguous(), onto_x.T.contiguous(), onto_y, maps.scale


class _ShotLines(LinearOperator):
    """``([coefficients,] z, y, x)`` to every shot's lines ``(coils, lines, x)``,
    each shot reading the image in its own pose.  Along ``x`` the lines are still
    positions: a transform along it follows.

    A shot holds one posed volume; the coils are read from it a tile of ``x`` at a
    time, so there are no coil images."""

    _native = True
    _into = True
    toeplitz = True  # A^H A in a product is ``N``: no lines

    def __init__(self, maps, shots, across, grid, basis, weights, still) -> None:
        self.maps, self.shots, self.across = maps, shots, across
        self._factor: list = []  # the maps in the shots' products, made once
        tables = _with_tables(maps.device)
        self.kernels = _made_in_tiles(maps) if tables else None
        self.grid, self.basis, self.weights = grid, basis, weights
        self.still = still  # the phase that moves with the object, out of the maps
        self.count = sum(s["row"].numel() for s in shots)
        lead = () if basis is None else (basis.shape[1],)
        self.ishape = (*lead, *grid)
        self.oshape = (maps.shape[0], self.count, grid[-1])
        self._shape_of_lines = self.oshape[1:]
        self.adjoint = self.normal = False
        self.phase = still

    def _posed(self, passes: torch.Tensor, phase) -> _ShotLines:
        """The same lines in other poses, sharing everything else."""
        new = object.__new__(type(self))
        new.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        new._passes = constant(passes).contiguous()
        new._there = new._passes.to(self.maps.device)
        new._back = _backwards(new._there)
        if recorded(passes):
            new._live = passes
        if phase is not None:
            new.phase = phase if self.still is None else self.still * phase
        return new

    @property
    def _label(self) -> str:
        moved = int(self._passes.any(2).any(1).sum())
        what = "normal, " if self.normal else ""
        return f"{what}{len(self.shots)} shots, {moved} moved, one volume at a time"

    def _name(self) -> str:
        return "ShotLines" + (".N" if self.normal else ".H" if self.adjoint else "")

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _normal(self) -> LinearOperator:
        if self.adjoint:
            return self._squared()
        new = object.__new__(type(self))
        new.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        new.normal, new.oshape = True, self.ishape
        return new

    # -- a shot ---------------------------------------------------------------------

    def _mine(self, s: int, y: torch.Tensor) -> torch.Tensor:
        """The lines of shot ``s`` among ``(coils, lines, x)``: where they lie."""
        at = sum(t["row"].numel() for t in self.shots[:s])
        return y.narrow(1, at, self.shots[s]["row"].numel())

    def _pass(self, s: int, what: int, work, **more) -> None:
        """The passes of shot ``s``, with its row of the basis and the phase."""
        basis = None if self.basis is None else self.basis[s]
        if basis is not None:  # a frame has shots of its own: the others stay out
            first, last = self._span(s)
            basis = basis[first:last]
            for images in ("load", "add"):
                given = more.get(images, ())
                more[images] = [v if v is None else v[first:last] for v in given]
        numbers = self._back if what in (ADJOINT, GRADIENT) else self._there
        dressed = {"basis": basis, "phase": self.phase}
        _move(numbers[s], self.grid, what, work, **dressed, **more)

    def _sums(self) -> torch.Tensor:
        """Room for the derivatives by the numbers of every pass, in the order of the
        way back (``_found``)."""
        return torch.zeros_like(self._back)

    @staticmethod
    def _found(sums: torch.Tensor) -> torch.Tensor:
        return sums.flip(-2).cpu()

    def _span(self, s: int) -> tuple[int, int]:
        """From the first to the last coefficient that shot ``s`` sees."""
        spans = self.__dict__.get("_spans")
        if spans is None:
            seen = [row.nonzero().ravel().tolist() for row in self.basis.cpu()]
            spans = self._spans = [(v[0], v[-1] + 1) if v else (0, 1) for v in seen]
        return spans[s]

    def _room(self, t: dict, way: int) -> int:
        """What a card's kernels hold between them: half a volume, or what one
        coil takes at least.

        There or back, coils or partitions wait for one another with that where a
        pass has a half way: with maps as kernels, or more rows than one pass makes.
        An A40, 32 x 432 x 496, 32 coils, from half a volume to one and a half
        (bench_motion_room.py): adjoint with kernels 53.2 ms and 340 MiB to 33.2 and
        392, random lines 188 and 1507 to 146 and 1531; the encoding, whose answer is
        larger than that, 35 ms to 21 and 195 to 154.  With both, 800 ms to 179 with
        four volumes.  Not where that is more than an eighth of what is free."""
        size, many = math.prod(self.grid), t["residue"].numel() > 32  # ROWS, shots.cu
        halves = 1
        if way != NORMAL and (many or self.kernels[0] is not None):
            halves = 8 if many and self.kernels[0] is not None else 3
            if 8 * halves * size // 2 > available(self.maps.device) // 8:
                halves = 1
        return max(self._least(t, way), halves * size // 2)

    def _least(self, t: dict, way: int) -> int:
        nz, ny, nx = self.grid
        rows, sets = t["residue"].numel(), t["group"][1:] - t["group"][:-1]
        many = int(sets.max()) if way == NORMAL else nz
        if self.kernels[0] is None:
            # More rows than a pass of the card makes go half the way first (ROWS of
            # shots.cu, 4 in the tests on the CPU).
            half = t["fold"].shape[0] * t["small"].shape[1] if rows > 4 else 0
            if way == NORMAL:
                return many * (ny + rows + half) * nx
            return (nz * rows + half) * nx
        # The image's spectrum, a coil's kernels, the transform's half way.
        places, my = t["deep_residue"].numel(), self.kernels[0].shape[2]
        half = t["deep_fold"].shape[0] * t["deep_small"].shape[1]
        if way == NORMAL:
            return many * (2 * places + max(rows + my, half)) * nx
        return (nz * rows + places + max(my, half)) * nx

    def _by_compiler(self, s: int) -> LinearOperator | None:
        """The normal operator of shot ``s`` at rest as that of its pattern, where the
        compiler has a kernel for it: regular lines fold (runtime/cuda/lines/fold.cuh),
        and with many lines a transform there and back costs less than what they say
        apart.  It makes no coil's image either and writes over the volume it reads
        (docs/design/rules-in-mlir.md, "Motion by shots").  None: by the lines."""
        t, device = self.shots[s], self.maps.device
        # A40, three shots, 12 coils: with irregular lines 53.0 ms and 157 MiB for 74.8
        # and 262 by hand; a shot of regular ones 2.8 for 5.2.  With maps as kernels
        # it is not timed there: MRLANG_SHOTS_BY_HAND=0 asks for it.
        asked, card = os.environ.get("MRLANG_SHOTS_BY_HAND"), device.type == "cuda"
        kept = isinstance(self.maps, KernelMaps)
        if asked == "1" or (card and kept and asked != "0"):
            return None
        if asked == "lines":  # by the acquired lines alone, to time that
            return None
        if "normal" not in t:
            t["normal"] = None
            if t["pattern"] is not None:
                from ._encodings import Sense

                maps = coils_of(self.maps, self.grid) if kept else self.maps
                N = Sense(maps, mask=t["pattern"].to(device)).N
                found = _lattice.stand_in(N, device)
                parts = found._factors()
                inside = not kept or any(type(f) is Made for f in parts)
                few = (
                    (kept or not card)
                    and self._few(t)
                    and not any(type(f) is Fold for f in parts)
                )
                inside = inside and found is not N and not few
                if inside and _runtime.line_kernel(found, device):
                    t["normal"] = N
        return t["normal"]

    def _few(self, t: dict) -> bool:
        """Whether the normal operator goes faster by the lines that there are
        (runtime/cuda/lines/lined.cuh) than by whole transforms (columns.cuh): on a
        processor, and on a card with maps as k-space kernels, which are then not made
        for every place.  4 cores, 32 x 432 x 496, 12 coils, random lines, one in 32, 8,
        4, ms: maps 211, 245, 339 for 303, 318, 336; k-space kernels 246, 377, 442 for
        464, 440, 309, on a busier machine.  A40, three shots of random lines, one in 32,
        kernels of 24, 12 and 32 coils: whole transforms 81 and 368, the encoding and its
        adjoint by the lines 60 and 139 together."""
        nz, ny, _ = self.grid
        return 8 * t["row"].numel() <= nz * ny

    def _through(self, s: int, way: int, image, lines=None) -> None:
        """The coils and the transform onto the lines of shot ``s``, or back."""
        t = self.shots[s]
        if way == NORMAL and (N := self._by_compiler(s)) is not None:
            if self.still is not None:
                image.mul_(self.still.conj())
            made = _apply._run(N, image, spend=True)
            if made.data_ptr() != image.data_ptr():
                image.copy_(made)
            if self.still is not None:
                image.mul_(self.still)
            return
        if not _with_tables(image.device):
            if way != SPREAD and self.still is not None:
                image.mul_(self.still.conj())
            A = self._products(s)[way]
            if way == READ:
                _written(A, image, lines) or self._plainly(s, image, lines)
            elif way == SPREAD:
                _written(A, lines, image) or self._plainly(s, None, lines, image)
            elif not _written(A, image, image):
                lines = self.maps.shape[0], t["row"].numel(), self.grid[2]
                held = image.new_empty(lines)
                self._plainly(s, image, held)
                self._plainly(s, None, held, image)
            if way != READ and self.still is not None:
                image.mul_(self.still)
            return
        if lines is not None:
            # Every coil's lines of a shot in one piece, as the kernel has them.
            whole = lines.is_contiguous()
            packed = lines if whole else torch.empty_like(lines).contiguous()
        if way != SPREAD and self.still is not None:
            image.mul_(self.still.conj())
        w = None
        if self.weights is not None:
            w = self._mine(s, self.weights[None, :, None])
        if way == SPREAD:
            if w is not None:
                packed = lines * w.conj()
            elif not whole:
                packed.copy_(lines)
        coils, (nz, ny, nx) = self.maps.shape[0], self.grid
        start, column, value = t["along"]
        problem = _Read(
            *(
                None if self.kernels[0] is not None else _at(self.maps),
                _at(image),
                None if lines is None else _at(packed),
            ),
            *(_at(t[k]) for k in ("fold", "small", "residue", "row", "partition")),
            _Table(*map(_at, self.across)),
            _at(t["kind"]),
            _Table(_at(start), _at(column), _at(value)),
            *(_at(t[k]) for k in ("group", "member", "place", "first", "line")),
            None,
            *(coils, nz, ny, nx, t["row"].numel(), len(t["residue"])),
            *(len(t["fold"]), t["g"], len(t["group"]) - 1, way, 0),
            *map(_at, self.kernels),
        )
        if self.kernels[0] is not None:
            problem.my, problem.mx = self.kernels[0].shape[2:]
            for name in ("fold", "small", "residue", "first"):
                setattr(problem, f"deep_{name}", _at(t[f"deep_{name}"]))
            for name in ("meet", "meets", "pair"):
                setattr(problem, name, _at(t[name]))
            problem.places = t["deep_residue"].numel()
            problem.deep_residues, problem.deep_g = len(t["deep_fold"]), t["deep_g"]
        problem.small_first = _at(t["small_first"])
        problem.space = room = self._room(t, way)
        _call(image.device, problem, room)
        if way == READ:
            if w is not None:
                packed.mul_(w)
            if not whole:
                lines.copy_(packed)
        if way != READ and self.still is not None:
            image.mul_(self.still)

    def _products(self, s: int) -> tuple[LinearOperator, ...]:
        """Shot ``s``, its adjoint and both (READ, SPREAD, NORMAL) as products that the
        compiler has kernels for."""
        t = self.shots[s]
        if "products" not in t:
            if not self._factor:
                C = coils_of(self.maps, self.grid)
                kept = isinstance(self.maps, KernelMaps)
                made = (Made(C), C.scale) if kept else (C, None)
                if kept:  # a card's kernel looks on the host for the frequencies
                    made[0].by[1] = made[0].by[1].cpu()
                self._factor.append(made)
            A = _line_product(*self._factor[0], *t["uncentred"])
            t["products"] = A, A.H, A.H @ A
        return t["products"]

    def _plainly(self, s: int, image, lines, out=None) -> None:
        """The lines of an image, or with ``out`` the image of lines, step by step,
        where there is no kernel: a coil's image at a time."""
        at, w, across = (
            v if v is None else v.to(lines.device) for v in self.shots[s]["uncentred"]
        )
        nz, ny, nx = self.grid
        if out is not None:
            out.zero_()
        for c in range(self.maps.shape[0]):
            m = self.maps
            if isinstance(m, KernelMaps):
                given = self.grid, None, m.oversampling, m.scale
                sees = kernels_to_maps(m.kernels[c : c + 1], *given)[0]
            else:
                sees = m[c]
            if out is None:
                k = torch.fft.fft(sees * image, dim=1, norm="ortho")
                if across is None:
                    k = torch.fft.fft(k, dim=0, norm="ortho")
                else:
                    k = torch.tensordot(across, k, 1)
                lines[c] = w[:, None] * k.reshape(-1, nx)[at.long()]
                continue
            k = lines.new_zeros((nz if across is None else len(across)) * ny, nx)
            k.index_add_(0, at.long(), w.conj()[:, None] * lines[c])
            k = k.view(-1, ny, nx)
            if across is None:
                k = torch.fft.ifft(k, dim=0, norm="ortho")
            else:
                k = torch.tensordot(across.mH, k, 1)
            out += sees.conj() * torch.fft.ifft(k, dim=1, norm="ortho")

    # -- all of them ------------------------------------------------------------------

    def _volume(self, x: torch.Tensor) -> torch.Tensor:
        return torch.empty(self.grid, dtype=torch.complex64, device=x.device)

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        if x.device != self.maps.device:
            raise ValueError(
                f"the input is on {x.device} but the maps are on {self.maps.device}"
            )
        if out is None:
            out = torch.empty(self.oshape, dtype=torch.complex64, device=x.device)
        if self.normal or self.adjoint:
            out.zero_()
        volume = self._volume(x)
        for s, t in enumerate(self.shots):
            if not t["row"].numel():
                continue
            if self.adjoint:
                self._through(s, SPREAD, volume, self._mine(s, x))
            else:
                self._pass(s, FORWARD, [volume], load=[x])
                if not self.normal:
                    self._through(s, READ, volume, self._mine(s, out))
                    continue
                self._through(s, NORMAL, volume)
            self._pass(s, ADJOINT, [volume], add=[out])
        return out

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        return _Posed.apply(x, self._live, self)

    def _by_poses(self, image, lines, out=None) -> torch.Tensor:
        """``Re <dA image, lines>`` by the numbers of every pass, ``(shots, 5, 3)``;
        ``A^H lines`` is added to ``out``.  Two volumes at a time: a pass is
        unitary, so the way back meets again what the way there had."""
        found = self._sums()
        moved, back = self._volume(image), self._volume(image)
        for s, t in enumerate(self.shots):
            if t["row"].numel():
                self._through(s, SPREAD, back, self._mine(s, lines))
                self._pass(s, FORWARD, [moved], load=[image])
                more = {} if out is None else {"add": [None, out]}
                self._pass(s, GRADIENT, [moved, back], by=found[s], **more)
        return self._found(found)

    def _there_and_back(self, image, dimage, rates, out, only=None) -> torch.Tensor:
        """``_by_poses`` of ``_along_poses``, a shot at a time from its lines to
        its lines: no samples, and a posed volume less than one after the other.
        ``dimage`` None: the poses alone.  ``only``: of this shot."""
        found, rates = self._sums(), rates.to(self._there)
        moved, change = self._volume(image), self._volume(image)
        for s, t in enumerate(self.shots):
            if t["row"].numel() and only in (None, s):
                work, load = [moved, change], [image, dimage]
                self._pass(s, TANGENT, work, load=load, by=rates[s])
                self._through(s, NORMAL, change)
                self._pass(s, GRADIENT, work, add=[None, out], by=found[s])
        return self._found(found)

    def _normal_by_poses(self, x, g, out) -> torch.Tensor:
        """``Re <dN x, g>`` by the numbers of every pass; ``N g`` is added to
        ``out``.  A shot is ``T^H M T`` with only ``T`` posed, so that this is
        ``Re <dT x, M T g> + Re <dT g, M T x>``: two volumes and no lines."""
        found = self._sums()
        moved, back = self._volume(x), self._volume(x)
        for s, t in enumerate(self.shots):
            if t["row"].numel():
                for one, other, into in ((x, g, out), (g, x, None)):
                    self._pass(s, FORWARD, [back], load=[other])
                    self._through(s, NORMAL, back)
                    self._pass(s, FORWARD, [moved], load=[one])
                    more = {} if into is None else {"add": [None, into]}
                    self._pass(s, GRADIENT, [moved, back], by=found[s], **more)
        return self._found(found)

    def _lines_of(self, x) -> torch.Tensor:
        """The shape of all lines, without any."""
        lead = self.maps.shape[0], *self._shape_of_lines
        return torch.empty(1, dtype=x.dtype, device=x.device).expand(lead)

    def _recorded_gradient(self, x, g, live) -> tuple[torch.Tensor, torch.Tensor]:
        """What ``_Posed.backward`` gives, by steps that are recorded."""

        def posed(s, x):
            if self.basis is not None:
                x = torch.tensordot(self.basis[s], x, 1)
            return _moved(x if self.phase is None else self.phase * x, live[s], False)

        def images(s, v):
            v = v if self.phase is None else self.phase.conj() * v
            if self.basis is None:
                return v
            return self.basis[s].conj().view(-1, 1, 1, 1) * v

        if self.adjoint:
            out = torch.zeros_like(self._lines_of(g)).contiguous()
        else:
            out = torch.zeros(self.ishape, dtype=g.dtype, device=g.device)
        found = []
        for s, t in enumerate(self.shots):
            if not t["row"].numel():
                found.append(torch.zeros_like(live[s]))
                continue
            if self.normal:
                here, there = posed(s, x), posed(s, g)
                back, one = _back(here, _AtRest.apply(there, self, s, NORMAL), live[s])
                _, two = _back(there, _AtRest.apply(here, self, s, NORMAL), live[s])
                found.append(one + two)
            else:
                image, lines = (g, x) if self.adjoint else (x, g)
                here, lines = posed(s, image), self._mine(s, lines)
                there = _AtRest.apply(lines, self, s, SPREAD)
                back, one = _back(here, there, live[s])
                found.append(one)
                if self.adjoint:
                    lines = _AtRest.apply(here, self, s, READ)
                    self._mine(s, out).copy_(lines)
                    continue
            out = out + images(s, back)
        return out, torch.stack(found)

    def _along_poses(self, x, dx, rates) -> torch.Tensor:
        """``A dx + dA x``, or for the adjoint ``A^H dx + dA^H x``, or for the
        normal ``N dx + dN x``."""
        out = torch.zeros(self.oshape, dtype=torch.complex64, device=x.device)
        a, b = self._volume(x), self._volume(x)
        rates = rates.to(self._there).contiguous()
        turned = _backwards(rates)
        for s, t in enumerate(self.shots):
            if not t["row"].numel():
                continue
            if self.adjoint or self.normal:
                if self.normal:
                    self._pass(s, TANGENT, [a, b], load=[x, dx], by=rates[s])
                    self._through(s, NORMAL, a)
                    self._through(s, NORMAL, b)
                else:
                    self._through(s, SPREAD, a, self._mine(s, x))
                    if dx is None:
                        b.zero_()
                    else:
                        self._through(s, SPREAD, b, self._mine(s, dx))
                _move(self._back[s], self.grid, TANGENT, [a, b], by=turned[s])
                _onto(out, b, None if self.basis is None else self.basis[s], self.phase)
            else:
                self._pass(s, TANGENT, [a, b], load=[x, dx], by=rates[s])
                self._through(s, READ, b, self._mine(s, out))
        return out


class _ShotSamples(_ShotLines):
    """The same for shots that are not Cartesian, onto ``(coils, shots, *samples)``:
    ``encodings`` has a :func:`Sense` for every shot, made once for all poses."""

    def __init__(self, maps, encodings, grid, basis, still, toeplitz) -> None:
        self.maps, self.encodings, self.grid = maps, encodings, grid
        self.found = {"toeplitz": toeplitz}  # shared by all poses
        self.basis, self.still, self.phase = basis, still, still
        samples = encodings[0].oshape[1:]
        some = torch.empty(samples, device="meta")
        self.shots = [{"row": some}] * len(encodings)
        lead = () if basis is None else (basis.shape[1],)
        self.ishape = (*lead, *grid)
        self.oshape = (maps.shape[0], len(encodings), *samples)
        self._shape_of_lines = self.oshape[1:]
        self.adjoint = self.normal = False

    def _name(self) -> str:
        return "ShotSamples" + (".N" if self.normal else ".H" if self.adjoint else "")

    def _mine(self, s: int, y: torch.Tensor) -> torch.Tensor:
        return y.select(1, s)

    def _through(self, s: int, way: int, image, lines=None) -> None:
        from ._apply import _run

        E = self.encodings[s]
        if way != SPREAD and self.still is not None:
            image.mul_(self.still.conj())
        if way == READ:
            lines.copy_(_run(E, image))
            return
        if way == SPREAD:
            made = _run(E.H, lines.contiguous())
        elif self._by_functions(s, image):
            made = _run(E.N, image)
        else:
            made = _run(E.H, _run(E, image))
        image.copy_(made)
        if self.still is not None:
            image.mul_(self.still)

    def _by_functions(self, s: int, image) -> bool:
        """Whether a shot's normal is a convolution, for which every shot holds a
        function on the grid of twice the size, or goes by its samples.  A shot has
        few samples, and then there and back is no slower: timed once, on a shot."""
        from ._apply import _run

        found = self.found
        if found["toeplitz"] is None:
            room = 4 * 8 * math.prod(self.grid) * len(self.shots)
            found["toeplitz"] = room <= available(image.device) // 8
            if found["toeplitz"]:
                E = self.encodings[s]
                ways = (lambda: _run(E.H, _run(E, image)), lambda: _run(E.N, image))
                there, folded = (
                    min(_seconds(call, image.device) for _ in range(3)) for call in ways
                )
                found["toeplitz"] = folded < 0.9 * there
                if not found["toeplitz"]:
                    E._kept.pop("N", None)
        return found["toeplitz"]


def _seconds(call, device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start


class _AtRest(torch.autograd.Function):
    """``_ShotLines._through``, recorded: from a volume to the lines of a shot, back,
    or both."""

    @staticmethod
    def forward(ctx, x, op, s, way):
        ctx.given = op, s, way
        x = x.resolve_conj().contiguous()
        if way == NORMAL:
            out = x.clone()
            op._through(s, way, out)
        elif way == READ:
            out = torch.empty_like(op._mine(s, op._lines_of(x))).contiguous()
            op._through(s, way, x.clone(), out)
        else:
            out = op._volume(x)
            op._through(s, way, out, x)
        return out

    @staticmethod
    def backward(ctx, g):
        op, s, way = ctx.given
        back = {READ: SPREAD, SPREAD: READ, NORMAL: NORMAL}[way]
        return _AtRest.apply(g, op, s, back), None, None, None


class _Posed(torch.autograd.Function):
    """Lines of posed images, differentiable in the image and in the poses.  It
    keeps its input and no volume of a shot."""

    @staticmethod
    def forward(ctx, x, live, op):
        ctx.op, ctx.device = op, live.device
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, live)
        ctx.save_for_forward(x)
        return op._apply_native(x.resolve_conj().contiguous())

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None
        op, (x, live) = ctx.op, ctx.saved_tensors
        if recorded(x, g, live):
            return *op._recorded_gradient(x, g, live), None
        x, g = (t.resolve_conj().contiguous() for t in (x, g))
        if op.normal:
            out = torch.zeros(op.ishape, dtype=torch.complex64, device=x.device)
            found = op._normal_by_poses(x, g, out)
            return out, found.to(ctx.device), None
        # Of y = A^H v: Re <dA^H v, g> = Re <dA g, v>, and the gradient of v is A g.
        if op.adjoint:
            out = op._turned()._apply_native(g)
            return out, op._by_poses(g, x).to(ctx.device), None
        out = torch.zeros(op.ishape, dtype=torch.complex64, device=x.device)
        found = op._by_poses(x, g, out)
        return out, found.to(ctx.device), None

    @staticmethod
    def jvp(ctx, dx, dlive, _):
        op, (x,) = ctx.op, ctx.saved_tensors
        given = [None if t is None else t.resolve_conj().contiguous() for t in (x, dx)]
        zero = torch.zeros(len(op.shots), 5, 3)
        return op._along_poses(*given, zero if dlive is None else dlive)


# --- the encoding -----------------------------------------------------------------


class ShotSense:
    r"""SENSE of a segmented 3-D scan whose every shot has a pose of its own.

    ``ShotSense(maps, masks, voxel_size).posed(rotations, shifts)`` is a
    :class:`LinearOperator` from the image to the samples.  What does not depend
    on the poses is shared by all operators made from one ``ShotSense``.

    With ``coil_frame="scanner"``, coils that stay where they are, shot ``s``
    reads ``M_s F S T_s x``: the object is posed (:class:`RigidTransform`), then
    seen by the coils.  With ``"object"`` the coils move with the object, and the
    samples are those of ``S x`` at turned positions of k-space, a NUFFT.  That is
    an approximation for coils that stay.

    ``A.N`` holds one posed volume, however many shots and coils there are, and
    never forms the samples (scanner's frame).  ``A`` is differentiable in
    ``rotations`` and ``shifts``, and ``joint`` has them as unknowns.

    Parameters
    ----------
    maps : ``(coils, z, y, x)``
        Or k-space kernels, see ``kernels``.
    masks : boolean ``(shots, z, y)``, optional
        The phase encodes of every shot; a line belongs to one of them at most.
        Samples are then ``(coils, z, y, x)``, zero where nothing was acquired.
    voxel_size : ``(z, y, x)``
        In the unit of the shifts.
    positions : integers ``(shots, lines, 2)``, optional
        Instead of ``masks``: partition and phase encode of every line, ``-1`` for
        padding.  Samples are ``(coils, shots, lines, x)``: nothing the size of
        the grid is held for them, and lines may repeat.
    basis : ``(coefficients, shots)``, optional
        A temporal basis over the shots, laid out as in :func:`Sense`: the image
        is ``(coefficients, z, y, x)`` and shot ``s`` sees
        ``sum_k basis[k, s] x[k]``.
    slice_phase : complex ``(z, partitions)``, optional
        What a partition's line reads across ``z``, in place of the Fourier
        transform.  For simultaneous slices: the phases of the slices that are
        excited together and zero elsewhere, a column for every set of slices and
        step of the shift between them.  With ``positions``, or ``masks`` of
        ``(shots, partitions, y)``.
    traj : ``(shots, *samples, 3)``, optional
        Instead of ``masks``: non-Cartesian shots, as for :func:`Sense`, ``(x, y,
        z)`` in grid units.  Samples are ``(coils, shots, *samples)``.  What was
        acquired in one pose is best given as one shot: with coils that stay every
        shot has a NUFFT of its own, and a volume is posed for it.  With coils
        that move there is one NUFFT for all.
    weights : ``(shots, lines)``, optional
        A factor for every line, with ``positions``; ``(shots, *samples)``, for
        every sample, with ``traj``.
    moving_phase : ``(z, y, x)``, optional
        An image whose phase was put into the maps but moves with the object.
    coil_frame : ``"scanner"`` or ``"object"``
    kernels : bool, int or a size per axis
        As in :func:`Sense`.  ``True``: ``maps`` are k-space kernels ``(coils,
        *size)``, as NLINV has them, for an image of ``image_shape``.  A number,
        such as 24: kernels of that size are made from the maps.  A
        :class:`CoilKernels` goes in as it is.  The maps are then made where they
        are used, a tile at a time, and are never in memory.
    toeplitz : bool, optional
        With ``traj`` and coils that stay: whether ``A.N`` keeps a function on the
        grid of twice the size for every shot, or goes by the samples, which takes
        no memory.  By default what is faster, as long as the functions fit an
        eighth of the free memory.
    """

    def __init__(
        self,
        maps: torch.Tensor,
        masks: torch.Tensor | None = None,
        voxel_size: Sequence[float] = (1.0, 1.0, 1.0),
        *,
        positions: torch.Tensor | None = None,
        traj: torch.Tensor | None = None,
        basis: torch.Tensor | None = None,
        slice_phase: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        moving_phase: torch.Tensor | None = None,
        coil_frame: str = "scanner",
        kernels: bool | int | Sequence[int] = False,
        image_shape: Sequence[int] | None = None,
        toeplitz: bool | None = None,
    ) -> None:
        if coil_frame not in ("scanner", "object"):
            raise ValueError(f"coils move with the scanner or object, not {coil_frame}")
        if kernels is not False or isinstance(maps, CoilKernels):
            maps = read_maps(maps, kernels, image_shape)
        if maps.dim() != 4:
            raise ValueError(f"maps are (coils, z, y, x), not {tuple(maps.shape)}")
        if sum(given is not None for given in (masks, positions, traj)) != 1:
            raise ValueError("give the lines as masks or as positions, or a traj")
        for part in (maps, traj, basis, slice_phase, weights, moving_phase):
            if tracked(part):
                raise NotImplementedError(
                    "of an encoding with poses only these and the image have "
                    "derivatives: its maps, samples, weights and phases are constants"
                )
        device = maps.device
        if not isinstance(maps, KernelMaps):
            maps = maps.resolve_conj().to(torch.complex64).contiguous()
        self.maps = maps
        self.grid = nz, ny, nx = tuple(int(n) for n in maps.shape[1:])
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.coil_frame = coil_frame
        self.traj, self._still, self._toeplitz = None, None, toeplitz
        if traj is not None:
            if slice_phase is not None:
                raise ValueError("phases over the slices go with lines, not a traj")
            self._non_cartesian(traj, weights, basis, moving_phase)
            return
        if slice_phase is None:
            k = torch.arange(nz) - nz // 2
            across = _phases(k, k, nz) / math.sqrt(nz)
        else:
            across = slice_phase.to("cpu", torch.complex128).resolve_conj().mT
            if across.dim() != 2 or across.shape[1] != nz:
                raise ValueError(
                    f"phases over {nz} slices are ({nz}, partitions), "
                    f"not {tuple(slice_phase.shape)}"
                )
        self.partitions = len(across)
        if masks is not None:
            masks = masks.to("cpu", torch.bool)
            if tuple(masks.shape[1:]) != (self.partitions, ny):
                raise ValueError(
                    f"masks are (shots, {self.partitions}, {ny}), "
                    f"not {tuple(masks.shape)}"
                )
            if int(masks.sum(0).max()) > 1:
                raise ValueError(
                    "a line belongs to more than one shot: give positions, "
                    "which keep every shot's samples apart"
                )
            if weights is not None:
                raise ValueError("weights go with positions, a number a line")
            self.shape = None
            shots = [m.nonzero() for m in masks]
        else:
            positions = torch.as_tensor(positions).to("cpu", torch.int64)
            if positions.dim() != 3 or positions.shape[-1] != 2:
                raise ValueError(
                    f"positions are (shots, lines, 2), not {tuple(positions.shape)}"
                )
            self.shape = tuple(positions.shape[:2])
            valid = (positions != -1).any(-1)
            limit = torch.tensor([self.partitions, ny])
            if ((positions < 0) | (positions >= limit))[valid].any():
                raise ValueError(f"a line lies outside {tuple(limit.tolist())}")
            shots = [p[v] for p, v in zip(positions, valid, strict=True)]
            if weights is not None:
                if tuple(weights.shape) != self.shape:
                    raise ValueError(f"weights are {self.shape}, a number a line")
                weights = weights.to("cpu", torch.complex64)[valid]
            self._valid = valid
        self.shots = len(shots)
        basis = self._over_shots(basis)
        phase = self._moving(moving_phase)
        self._lines = torch.cat(shots)
        self._owner = torch.repeat_interleave(torch.tensor([len(p) for p in shots]))
        self._basis, self._weights = basis, weights
        if coil_frame == "object":
            if slice_phase is not None or basis is not None:
                raise NotImplementedError(
                    "coils that move with the object go with a 3-D transform "
                    "and no basis"
                )
            return
        parts = [None] * self.shots if weights is None else None
        parts = parts or weights.split([len(p) for p in shots])
        plain = slice_phase is None
        tables = []
        for p, w in zip(shots, parts, strict=True):
            t = {
                "row": p[:, 1],
                "pattern": _pattern(p, self.grid, w) if plain else None,
            }
            if _with_tables(device):
                t |= _shot_tables(p, across, ny, w, _kernel_along_y(maps))
            else:
                t["uncentred"] = _uncentred(p, across, self.grid, w, plain)
            tables.append({k: _moved_to(device, k, v) for k, v in t.items()})
        self._still = _ShotLines(
            self.maps,
            tables,
            tuple(t.to(device) for t in _sparse(across)),
            self.grid,
            None if basis is None else basis.T.contiguous(),
            None if weights is None else weights.to(device),
            phase,
        )

    def _over_shots(self, basis: torch.Tensor | None) -> torch.Tensor | None:
        if basis is None:
            return None
        if basis.dim() != 2 or basis.shape[1] != self.shots:
            raise ValueError(
                f"a basis is (coefficients, {self.shots} shots), "
                f"not {tuple(basis.shape)}"
            )
        return basis.to(self.maps.device, torch.complex64).resolve_conj()

    def _moving(self, phase: torch.Tensor | None) -> torch.Tensor | None:
        """The phase that moves with the object, of size one."""
        if phase is None:
            return None
        if self.coil_frame == "object":
            raise ValueError("a phase moves with the coils in the object's frame")
        phase = phase.to(self.maps.device, torch.complex64).reshape(self.grid)
        return torch.where(phase.abs() > 0, phase.sgn(), torch.ones_like(phase))

    def _non_cartesian(self, traj, weights, basis, moving_phase) -> None:
        if traj.dim() < 3 or traj.shape[-1] != 3:
            raise ValueError(f"a traj is (shots, *samples, 3), not {tuple(traj.shape)}")
        device = self.maps.device
        self.traj, self.shots = traj.to(device, torch.float32), len(traj)
        self._basis = self._over_shots(basis)
        if weights is not None:
            weights = weights.to(device, torch.complex64).resolve_conj()
            weights = weights.expand(traj.shape[:-1])
        self._weights, phase = weights, self._moving(moving_phase)
        if self.coil_frame == "object":
            return
        from ._encodings import Sense

        each = [None] * self.shots if weights is None else weights
        self._still = _ShotSamples(
            self.maps,
            [
                Sense(self.maps, traj=k, weights=w)
                for k, w in zip(self.traj, each, strict=True)
            ],
            self.grid,
            None if self._basis is None else self._basis.T.contiguous(),
            phase,
            self._toeplitz,
        )

    @property
    def ishape(self) -> tuple[int, ...]:
        lead = () if self._basis is None else (self._basis.shape[0],)
        return (*lead, *self.grid)

    def posed(self, rotations=None, shifts=None, phase=None) -> LinearOperator:
        """The encoding with these poses.

        ``rotations`` ``(shots, 3, 3)`` act on ``(x, y, z)`` column vectors about
        the centre of the grid, ``shifts`` ``(shots, 3)`` are ``(x, y, z)``; None is
        rest.  ``phase`` ``(z, y, x)`` multiplies the image before it is posed.
        """
        turn, move = _poses(self.shots, rotations, shifts)
        device = self.maps.device
        if phase is not None:
            if tracked(phase) and self.coil_frame == "scanner":
                raise NotImplementedError("a phase before the poses is a constant")
            phase = phase.to(device, torch.complex64).resolve_conj()
            phase = phase.expand(self.grid).contiguous()
        if self.coil_frame == "object":
            A = inner = self._turned_samples(turn, move)
            if self.traj is None:
                A = self._place() @ inner
                if "_make_normal" in inner.__dict__:
                    A._make_normal = inner._make_normal
            return A if phase is None else A @ Diagonal(phase, self.ishape)
        passes = shear_passes(turn, move, self.grid, self.voxel_size)
        return self._to_samples(self._still._posed(passes, phase))

    def _to_samples(self, A: LinearOperator) -> LinearOperator:
        """What ends with the shots' lines, up to the samples."""
        if self.traj is not None:
            return A
        whole = self._from_lines() @ A
        # The steps after the lines are unitary.  Said here, because a product with
        # poses to differentiate would go back to them for its normal operator, and
        # hold all lines.
        whole._make_normal = A._normal
        return whole

    def _from_lines(self) -> LinearOperator:
        """Lines still positions along ``x`` to the samples."""
        shape = self.maps.shape[0], len(self._lines), self.grid[-1]
        return self._place() @ FFT(shape, -1)

    def _place(self) -> LinearOperator:
        """From the lines, one after the other, to the samples as they are given."""
        coils, nx, device = self.maps.shape[0], self.grid[-1], self.maps.device
        if self.shape is None:
            grid = (coils, self.partitions, *self.grid[1:])
            return Sampled(self._lines.to(device), grid, ndim=3).H
        at = self._valid.nonzero().to(device)
        return Sampled(at, (coils, *self.shape, nx), ndim=3).H

    def _positions(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Of every sample its k in cycles per unit of length, ``(n, *samples, 3)``,
        and the shot of each of the ``n``: lines, or shots of any positions."""
        extent, device = self._extent().to(self.maps.device), self.maps.device
        if self.traj is not None:
            k = self.traj.to(torch.float64) / extent
            return k, torch.arange(self.shots, device=device)
        nz, ny, nx = self.grid
        partition, y = self._lines.to(device).unbind(-1)
        k = torch.stack(
            [
                (torch.arange(nx, device=device) - nx // 2).expand(len(y), nx),
                (y - ny // 2)[:, None].expand(-1, nx),
                (partition - nz // 2)[:, None].expand(-1, nx),
            ],
            -1,
        )
        return k / extent, self._owner.to(device)

    def _turned(self, turn, move) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions and weights of bartorch's ``rigid_encoding``: ``exp(-2 pi i k .
        d) F[S x](R^T k)``."""
        k, owner = self._positions()
        device, shape = k.device, k.shape[:-1]
        k = k.flatten(1, -2)
        traj = k @ turn.to(device)[owner] * self._extent().to(device)
        turns = (k @ move.to(device)[owner][..., None]).reshape(shape)
        weights = torch.polar(torch.ones_like(turns), -2 * math.pi * turns)
        if self._weights is not None:
            given = self._weights.to(device)
            weights = weights * (given if self.traj is not None else given[:, None])
        return traj.reshape(*shape, 3).float(), weights.to(torch.complex64)

    def _turned_samples(self, turn, move) -> LinearOperator:
        from ._encodings import Sense

        traj, weights = self._turned(turn, move)
        maps = self.maps
        if isinstance(maps, KernelMaps):
            maps = coils_of(maps, self.grid)
        more = {"stack": False} if self._basis is None else {"basis": self._basis}
        return self._recorded(
            Sense(maps, self.ishape, traj=traj, weights=weights, **more), traj, weights
        )

    def _extent(self) -> torch.Tensor:
        sizes = [n * v for n, v in zip(self.grid, self.voxel_size, strict=True)]
        return torch.tensor(sizes[::-1], dtype=torch.float64)

    def _of_a_coil(self, traj, weights) -> NUFFT:
        """The NUFFT of one coil's image."""
        lead = (1,) if self._basis is None else (1, len(self._basis))
        shape = *lead, *self.grid
        return NUFFT(traj, shape, weights=weights, basis=self._basis)

    def _map(self, c: int) -> torch.Tensor:
        """The map of one coil, made for the occasion where it is a kernel."""
        maps = self.maps
        if not isinstance(maps, KernelMaps):
            return maps[c]
        kernel = maps.kernels[c : c + 1]
        return CoilKernels(kernel, self.grid, maps.oversampling, maps.scale).weights[0]

    def _recorded(self, A, traj, weights) -> LinearOperator:
        """``A``, with a normal operator that has its derivative by the positions
        a coil at a time."""
        if recorded(traj, weights):
            same = object.__new__(type(A))  # or it would keep itself
            same.__dict__.update({k: v for k, v in A.__dict__.items() if k != "_kept"})
            A._make_normal = lambda: _TurnedNormal(self, same, traj, weights)
        return A

    def joint(
        self, rotations=None, shifts=None, unit=None, hold=None, like=None
    ) -> JointPoses:
        """The encoding with image and poses as unknowns: :class:`JointPoses`."""
        return JointPoses(self, rotations, shifts, unit, hold, like)

    def __repr__(self) -> str:
        what = f"{len(self._lines)} lines"
        if self.traj is not None:
            what = f"{self.traj[..., 0].numel()} samples"
        return (
            f"ShotSense({self.shots} shots, {what}, "
            f"{self.maps.shape[0]} coils in the {self.coil_frame}'s frame, {self.grid})"
        )


def _turning(w: torch.Tensor) -> torch.Tensor:
    """``exp([w]_x)`` of ``(..., 3)`` vectors."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    rows = ((o, -z, y), (z, o, -x), (-y, x, o))
    return torch.linalg.matrix_exp(
        torch.stack([torch.stack(row, -1) for row in rows], -2)
    )


class _Columns:
    """What ``J.N`` makes of every number of a pose: ``image``, a volume each, as
    real numbers ``(numbers, 2 voxels)``, and ``poses``, the small matrix between
    them.  Of a fit's derivatives one has them at a time."""

    #: For fewer normals they are never made.
    WORTH = 12
    #: The part of the memory free that they may take unasked.
    SHARE = 8

    def __init__(self, hold: bool | None) -> None:
        self.hold, self.pays = hold, None
        self.image = self.poses = self.owner = None
        self.seen = {}  # samples of the image (``_SampledJacobian``)
        self.calls = self.before = 0

    def wanted(self, owner, size: int, device, cost: int = 0) -> bool:
        """Counts a normal of ``owner``: whether it is to go by the columns.  A
        derivative does once it was used often enough, or the one before was.
        ``cost``: how many normals make up for making them."""
        if self.owner is None or self.owner() is not owner:
            self.before, self.calls = self.calls, 0
            self.owner, self.poses = weakref.ref(owner, self._drop), None
        self.calls += 1
        if self.poses is not None or self.hold is not None:
            return self.poses is not None or self.hold
        if max(self.before, self.calls - 1) < max(self.WORTH, cost):
            return False
        return self.image is not None or size <= available(device) // self.SHARE

    def _drop(self, owner) -> None:
        if self.owner is owner:
            self.image = self.poses = None

    def make(self, count: int, size: int, device, column) -> None:
        """``column(i, into)`` adds the volume of number ``i`` to ``into`` and
        returns its row of the small matrix."""
        if self.image is None:
            self.image = torch.empty(count, 2 * size, device=device)
        self.image.zero_()
        rows = [
            column(i, torch.view_as_complex(self.image[i].view(-1, 2))).cpu()
            for i in range(count)
        ]
        poses = torch.stack(rows)
        self.poses = ((poses + poses.mT) / 2).to(self.image)

    def apply(self, still: LinearOperator, x: torch.Tensor) -> torch.Tensor:
        """The normal, with ``still`` that of the image in known poses."""
        from ._apply import _run

        size = math.prod(still.ishape)
        out = torch.empty_like(x)
        image, into = (t[:size].view(still.ishape) for t in (x, out))
        made = _run(still, image, out=into)
        if made is not into:
            into.copy_(made)
        # The numbers of a pose are real: real products, with half the work.
        step = x[size:].real.contiguous()
        real = torch.view_as_real(out[:size]).view(-1)
        real.addmv_(self.image.mT, step)
        back = self.image @ torch.view_as_real(x[:size]).reshape(-1)
        out[size:] = back.addmv_(self.poses, step).to(out)
        return out


class _TurnedNormal(LinearOperator):
    """The normal operator of coils that move, with poses to differentiate: in the
    positions and weights of a NUFFT, ``traj`` and ``weights``."""

    _native = True

    def __init__(self, scan: ShotSense, encoding, traj, weights) -> None:
        self.scan = scan
        self.ishape = self.oshape = encoding.ishape
        self._live = traj, weights
        with torch.no_grad():
            self.still = encoding._normal()
        self.written = encoding

    def _reversed(self) -> LinearOperator:
        return self

    def _normal(self) -> LinearOperator:
        return self._squared()

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.still(x)

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        if any(fwAD.unpack_dual(v).tangent is not None for v in (x, *self._live)):
            return self.written.H(self.written(x))
        return _Turned.apply(x, *self._live, self)

    def _by_samples(self, x, g) -> tuple[torch.Tensor, torch.Tensor]:
        """The gradient of ``Re <N x, g>`` by positions and weights: that of the
        sum over the coils of ``Re <A x, A g>``, a coil at a time."""
        if self.scan._basis is None:
            room = 8 * 18 * math.prod(self.scan.grid)
            if room <= available(x.device) // 8:
                return self._by_correlation(x, g)
        leaves = [constant(v).requires_grad_() for v in self._live]
        found = [torch.zeros_like(v) for v in leaves]
        with torch.enable_grad():
            F = self.scan._of_a_coil(*leaves)
            for c in range(self.scan.maps.shape[0]):
                sens = self.scan._map(c)
                one, other = (F((sens * v).reshape(F.ishape)) for v in (x, g))
                value = (one.conj() * other).real.sum()
                for total, part in zip(
                    found, torch.autograd.grad(value, leaves), strict=True
                ):
                    total += part
        return tuple(found)

    def _by_recorded(self, x, g, live) -> list[torch.Tensor | None]:
        """The same made of steps that are recorded, for a second derivative.  By
        positions and weights that go into this product alone: ``g`` may have been
        made from ``live`` too, through this very step."""
        to = [t.view_as(t) for t in live]
        with torch.enable_grad():
            F = self.scan._of_a_coil(*to)
            value = 0.0
            for c in range(self.scan.maps.shape[0]):
                sens = self.scan._map(c)
                one, other = (F((sens * v).reshape(F.ishape)) for v in (x, g))
                value = value + (one.conj() * other).real.sum()
            asked = [t for t in to if t.requires_grad]
            found = iter(torch.autograd.grad(value, asked, create_graph=True))
        return [next(found) if t.requires_grad else None for t in to]

    #: Where the lags go through the NUFFT in four pieces of the image's size: a
    #: quarter of the memory, and as many points to read off again.  On four cores that
    #: took a quarter longer, with the peak elsewhere.
    HALVES = ("cuda",)

    def _by_correlation(self, x, g) -> tuple[torch.Tensor, torch.Tensor]:
        """The same from ``Re sum_c conj((A x)_c) (A g)_c`` as one function of k: that
        of the images' correlation, summed over the coils.  Three transforms onto the
        samples, however many coils.

        The function is real, so its spectrum on a grid of twice the size is held as
        real numbers, made in eight shifted grids of the image's size one after the
        other, and of the correlation only the lags from 0 up along x are needed."""
        scan, (traj, weights) = self.scan, (constant(v) for v in self._live)
        grid, device = scan.grid, x.device
        nz, ny, nx = grid
        total = torch.zeros([2 * n for n in grid], device=device)
        # exp(-i pi r / n): half a step of an axis.
        half = [
            torch.polar(torch.ones(n, device=device), -math.pi / n * _count(n, device))
            for n in grid
        ]
        moved = torch.empty((2, *grid), dtype=torch.complex64, device=device)
        one, other = torch.empty((2, *grid), dtype=torch.complex64, device=device)
        part = torch.empty(grid, device=device)
        for shift in itertools.product((0, 1), repeat=3):
            # On the image and not on every coil's.
            for v, into in zip((x, g), moved, strict=True):
                into.copy_(v)
                for d, by in enumerate(shift):
                    if by:
                        into *= half[d].reshape(-1, *[1] * (2 - d))
            part.zero_()
            for c in range(scan.maps.shape[0]):
                sens = scan._map(c)
                for v, into in zip(moved, (one, other), strict=True):
                    torch.mul(sens, v, out=into)
                    torch.fft.fftn(into, out=into)
                # Re conj(a) b, as real products.
                a, b = torch.view_as_real(one), torch.view_as_real(other)
                part.addcmul_(a[..., 0], b[..., 0]).addcmul_(a[..., 1], b[..., 1])
            total[tuple(slice(by, None, 2) for by in shift)] = part
        del one, other, a, b, moved, part
        # Lag n is empty: the images are n wide.
        lags = torch.fft.rfftn(total)
        del total
        # The lags along y and z, in the order of an FFT: those from 0 up and those
        # below, or all at once.
        halves = 2 if device.type in self.HALVES else 1
        if halves == 1:
            lags = torch.fft.fftshift(lags, (0, 1)).contiguous()
        box = [2 // halves * nz, 2 // halves * ny, nx]
        F = NUFFT(traj * traj.new_tensor([1, box[1] / ny, box[0] / nz]), (1, *box))
        size = weights.real**2 + weights.imag**2
        size = size * (math.sqrt(math.prod(box)) / math.prod(grid) ** 2 / 8)
        found = [torch.zeros_like(size) for _ in grid]
        for piece in itertools.product(range(halves), repeat=2):
            pairs = list(zip(box, piece, strict=False))
            below = zip(grid, piece, strict=False)
            # from 0 up, or from -n: one piece begins there, or the second of two
            first = [-n if p or halves == 1 else 0 for n, p in below] + [0]
            at = [slice(n * p, n * (p + 1)) for n, p in pairs]
            # A transform counts from the middle of its grid.
            places = zip(first, box, grid, strict=True)
            middle = [(f + b // 2) / n for f, b, n in places]
            turn = -2 * math.pi * (traj @ traj.new_tensor(middle[::-1]))
            turned = torch.polar(size.float(), turn.float())
            for d in range(3):  # x, y, z
                axis = 2 - d
                lag = _count(box[axis], device) + first[axis]
                # d/dk exp(-2 pi i k l / n), and the lags below 0 along x once more
                ramp = (-2j * math.pi / grid[axis] * lag).reshape(-1, *[1] * d)
                some = lags[(*at, slice(nx))].conj() * ramp.to(torch.complex64)
                some[..., 1:] *= 2
                found[d] += (F(some[None])[0] * turned).real
                del some
        # The size of a weight does not depend on the poses, and its phase cancels.
        return torch.stack(found, -1), torch.zeros_like(weights)


def _count(n: int, device) -> torch.Tensor:
    return torch.arange(n, device=device, dtype=torch.float32)


class _Turned(torch.autograd.Function):
    """``_TurnedNormal``, keeping its input alone."""

    @staticmethod
    def forward(ctx, x, traj, weights, op):
        ctx.op = op
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, traj, weights)
        return op._apply_native(x.resolve_conj().contiguous())

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None, None
        x, *live = ctx.saved_tensors
        if recorded(x, g, *live):
            by = ctx.op._by_recorded(x, g, live)
            return ctx.op._apply_live(g, False), *by, None
        x, g = (t.resolve_conj().contiguous() for t in (x, g))
        back = ctx.op._apply_native(g) if ctx.needs_input_grad[0] else None
        return back, *ctx.op._by_samples(x, g), None


class _SampledJacobian(LinearOperator):
    """The derivative by image and poses, as ``_PoseJacobian``, for coils that move:
    the poses are in the positions and weights of a NUFFT.  A sample changes by
    ``A dx``, by those of the image times each coordinate, and by ``A x``.

    A coil at a time.  The samples of the image, which stay from one iteration to
    the next, are held if they fit an eighth of the free memory; a normal operator is
    then one transform there and one back."""

    _native = True
    toeplitz = True  # J^H J in a product is ``N``: no samples of all coils

    #: The part of the memory free that the samples may take.
    SHARE = 8

    def __init__(self, scan: ShotSense, still, image, poses, by, columns) -> None:
        self.scan, self.still, self.image, self.columns = scan, still, image, columns
        #: Every shot's rotation and shift by its six numbers, (shots, 3, 4, 6).
        self.by = by.to(image.device)
        self.F = scan._of_a_coil(*(t.detach() for t in scan._turned(*poses)))
        self.ishape = (image.numel() + 6 * (scan.shots - 1),)
        self.oshape = (scan.maps.shape[0], *self.F.samples)
        self.adjoint = self.normal = False
        # Shared with the adjoint and the normal.  The derivative before this one
        # gives up what it held.
        columns.seen.clear()
        self.kept = columns.seen = {}

    def _name(self) -> str:
        what = ".N" if self.normal else ".H" if self.adjoint else ""
        return "Jacobian of image and poses" + what

    @property
    def _label(self) -> str:
        return ("normal, " if self.normal else "") + "a coil at a time"

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _normal(self) -> LinearOperator:
        if self.adjoint:
            return self._squared()
        new = object.__new__(type(self))
        new.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        new.normal, new.oshape = True, self.ishape
        return new

    def _seen(self, c: int, sens: torch.Tensor) -> torch.Tensor:
        """What coil ``c`` sees of the image times ``-2 pi i r / N`` for x, y and z,
        and of the image times ``-2 pi i``: ``(4, *samples)``."""
        held = self.kept
        if "seen" not in held:
            size = 4 * math.prod(self.oshape)
            fits = 8 * size <= available(self.image.device) // self.SHARE
            held["seen"] = [None] * self.oshape[0] if fits else None
        if held["seen"] is not None and held["seen"][c] is not None:
            return held["seen"][c]
        F, image = self.F, (sens * self.image).reshape(self.F.ishape)
        out = torch.empty((4, *F.samples), dtype=torch.complex64, device=image.device)
        for d in range(3):
            out[d] = F(image * F._ramp(d))[0]
        out[3] = -2j * math.pi * F(image)[0]
        if held["seen"] is not None:
            held["seen"][c] = out
        return out

    def _rates(self, steps: torch.Tensor) -> torch.Tensor:
        """By how much the numbers beside ``_seen`` change, ``(4, *samples)``."""
        k, owner = self.scan._positions()
        by = (self.by[1:] * steps[:, None, None]).sum(-1)
        by = torch.cat([by.new_zeros((1, 3, 4)), by])
        by[..., :3] *= self.scan._extent().to(by)
        rates = (k.flatten(1, -2) @ by[owner]).reshape(*k.shape[:-1], 4)
        return rates.float().movedim(-1, 0).contiguous()

    def _numbers(self, sums: torch.Tensor) -> torch.Tensor:
        """The adjoint of ``_rates``."""
        k, owner = self.scan._positions()
        each = k.flatten(1, -2).mT @ sums.movedim(0, -1).flatten(1, -2).to(k)
        by = each.new_zeros((self.scan.shots, 3, 4)).index_add_(0, owner, each)
        by[..., :3] *= self.scan._extent().to(by)
        return (self.by[1:] * by[1:, ..., None]).sum((1, 2)).reshape(-1)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        x, size = x.contiguous(), self.image.numel()
        count = self.ishape[0] - size
        if self.normal and count:
            if self.columns.wanted(self, 8 * size * count, x.device, count):
                return self._by_columns(x)
        return self._by_coils(x)

    def _by_coils(self, x: torch.Tensor, only: bool = False) -> torch.Tensor:
        """``only``: the image does not change."""
        F, size, device = self.F, self.image.numel(), x.device
        out = torch.zeros(self.oshape, dtype=torch.complex64, device=device)
        if not self.adjoint:
            step = x[:size].reshape(self.image.shape)
            rates = self._rates(x[size:].real.to(torch.float64).reshape(-1, 6))
        if self.adjoint or self.normal:
            into = out[:size].reshape(self.image.shape)
            sums = torch.zeros((4, *F.samples), device=device)
        for c in range(self.scan.maps.shape[0]):
            sens = self.scan._map(c)
            seen = self._seen(c, sens)
            if self.adjoint:
                y = x[c]
            else:
                y = torch.zeros(F.samples, dtype=torch.complex64, device=device)
                if not only:
                    y = F((sens * step).reshape(F.ishape))[0]
                for one, rate in zip(seen, rates, strict=True):
                    y.addcmul_(one, rate.to(y))
                if not self.normal:
                    out[c] = y
                    continue
            into.addcmul_(sens.conj(), F.H(y[None]).reshape(into.shape))
            for one, total in zip(seen, sums, strict=True):
                total += one.real * y.real + one.imag * y.imag
        if self.adjoint or self.normal:
            out[size:] = self._numbers(sums).to(out)
        return out

    def _by_columns(self, x: torch.Tensor) -> torch.Tensor:
        size, held = self.image.numel(), self.columns
        if held.poses is None:

            def column(i, into):
                one = torch.zeros_like(x)
                one[size + i] = 1
                got = self._by_coils(one, only=True)
                into.copy_(got[:size])
                return got[size:].real

            held.make(self.ishape[0] - size, size, x.device, column)
        return held.apply(self.still.N, x)


class _PoseJacobian(LinearOperator):
    """The derivative of a posed image's lines by the image and by six numbers for
    every shot but the first, one vector as in ``JointPoses``.  ``by``: every
    shot's shears by its six numbers, ``(shots - 1, 5, 3, 6)``.

    The normal is ``[[A^H A, B], [B^H, C]]``, with a column of ``B`` for every
    number of a pose.  By passes it takes two volumes a shot and twice the passes
    of ``A^H A``; with ``B`` held (:class:`_Columns`), ``A^H A`` and
    two products with a small matrix."""

    _native = True
    toeplitz = True  # J^H J in a product is ``N``: no lines

    def __init__(self, lines: _ShotLines, image, by, columns: _Columns) -> None:
        self.lines, self.image, self.by = lines, image, by
        self.columns = columns
        self.ishape = (image.numel() + 6 * by.shape[0],)
        self.oshape = lines.oshape
        self.adjoint = self.normal = False

    @property
    def _label(self) -> str:
        return ("normal, " if self.normal else "") + "two volumes, a shot at a time"

    def _name(self) -> str:
        what = ".N" if self.normal else ".H" if self.adjoint else ""
        return "Jacobian of image and poses" + what

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _normal(self) -> LinearOperator:
        if self.adjoint:
            return self._squared()
        new = _PoseJacobian(self.lines, self.image, self.by, self.columns)
        new.normal, new.oshape = True, self.ishape
        return new

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        size, x = self.image.numel(), x.contiguous()
        if self.normal and self.by.shape[0]:
            room = 8 * size * 6 * self.by.shape[0]
            if self.columns.wanted(self, room, x.device, self._pays()):
                return self._by_columns(x)
        if not self.adjoint:
            dimage = x[:size].reshape(self.image.shape)
            rates = x[size:].real.to("cpu", torch.float64).reshape(-1, 1, 1, 6)
            still = torch.zeros(1, 5, 3, dtype=torch.float64)
            rates = torch.cat([still, (self.by * rates).sum(-1)])
            if not self.normal:
                return self.lines._along_poses(self.image, dimage, rates)
        out = torch.zeros(
            size + 6 * self.by.shape[0], dtype=torch.complex64, device=x.device
        )
        into = out[:size].view(self.image.shape)
        if self.normal:
            found = self.lines._there_and_back(self.image, dimage, rates, into)
        else:
            found = self.lines._by_poses(self.image, x, into)
        found = (self.by * found[1:, ..., None]).sum((1, 2))
        out[size:] = found.reshape(-1).to(out)
        return out

    def _pays(self) -> int:
        """After how many normals the columns have paid for themselves.  They save
        the second volume's passes, half of ``T``, and take six times ``T`` and the
        lines' ``L`` to make: with many coils or lines, ``L`` is nearly all there
        is and they never do.  Timed once, on a shot."""
        held = self.columns
        if held.pays is None and held.hold is None:
            lines = self.lines
            s = 1 + int(lines._passes[1:].any(2).any(1).int().argmax())
            still = torch.zeros_like(lines._there[s])
            work = [lines._volume(self.image).zero_() for _ in range(2)]

            device = self.image.device

            def both() -> None:
                lines._pass(s, TANGENT, work, by=still)
                lines._pass(s, GRADIENT, work, by=still.clone())

            both()
            passes = _seconds(both, device)
            read = _seconds(lambda: lines._through(s, NORMAL, work[1]), device)
            held.pays = min(math.ceil(12 * (1 + read / max(passes, 1e-9))), 1 << 30)
        return held.pays or 0

    def _by_columns(self, x: torch.Tensor) -> torch.Tensor:
        size, held = self.image.numel(), self.columns
        if held.poses is None:
            held.make(6 * self.by.shape[0], size, x.device, self._column)
        return held.apply(self.lines.N, x)

    def _column(self, i: int, into: torch.Tensor) -> torch.Tensor:
        shot, number = divmod(i, 6)
        rates = torch.zeros(len(self.lines.shots), 5, 3, dtype=torch.float64)
        rates[shot + 1] = self.by[shot, ..., number]
        found = self.lines._there_and_back(
            *(self.image, None, rates, into.view(self.image.shape)),
            only=shot + 1,
        )
        row = torch.zeros(self.by.shape[0], 6, dtype=torch.float64)
        row[shot] = (self.by[shot] * found[shot + 1, ..., None]).sum((0, 1))
        return row.reshape(-1)


class JointPoses(NonlinearOperator):
    """Samples of an image and of the poses it is seen in, both unknown.

    The unknowns are one vector: the image, then six real numbers for every shot
    but the first, whose pose the image is in: a turn ``w`` and a shift ``e``, for
    ``R exp([w]_x)`` and ``d + e`` about the poses this was made with.  ``join`` and
    ``split`` go between the vector and its parts.  They are in units of ``unit``
    ``(radians, length)``: by default the turn and the shift that move the edge of
    the grid by a voxel.

    ``like``: an image such as the one a fit starts from.  It sets the units: a step
    then changes the samples by as much as the encoding makes of an image of size
    one.  Conjugate gradients treat image and poses alike this way, whatever the
    scale of the data (bartorch's ``estimate_rigid_motion`` scales its derivative by
    the poses for this).  Give it for real data.

    ``mr.gauss_newton(E.joint(), y, x0)`` fits both.

    ``hold``: whether the normal of the derivative keeps six volumes for every
    shot but the first, which saves half of the passes that move the image.  By
    default where that makes the solves shorter and the volumes fit an eighth of the
    memory free, or of the budget.  The result is the same.
    """

    def __init__(
        self, encoding: ShotSense, rotations, shifts, unit, hold=None, like=None
    ) -> None:
        self.encoding, self._columns = encoding, _Columns(hold)
        self.rotations, self.shifts = _poses(encoding.shots, rotations, shifts)
        if unit is None:
            length = min(encoding.voxel_size)
            far = max(
                n * v for n, v in zip(encoding.grid, encoding.voxel_size, strict=True)
            )
            unit = (2 * length / far, length)
        self.unit = tuple(float(u) for u in unit)
        self.size = math.prod(encoding.ishape)
        self.ishape = (self.size + 6 * (encoding.shots - 1),)
        self.oshape = encoding.posed(self.rotations, self.shifts).oshape
        if like is not None:
            self._set_units(like)

    def join(self, image: torch.Tensor, steps=None) -> torch.Tensor:
        """The vector of an image and of steps ``(shots - 1, 6)``, zero by default."""
        x = torch.zeros(self.ishape, dtype=torch.complex64, device=image.device)
        x[: self.size] = image.reshape(-1)
        if steps is not None:
            x[self.size :] = torch.as_tensor(steps).reshape(-1).to(x)
        return x

    def _set_units(self, like: torch.Tensor) -> None:
        """The unit of the turns and that of the shifts, by the size of the change
        that steps of either sign make together."""
        x = self.join(like.detach())
        size, steps = self.size, x.shape[0] - self.size
        J, still = self.linearize(x), torch.zeros_like(x)
        still[:size] = x[:size]
        seen = float(J(still).norm() / x.norm().clamp_min(1e-30))
        signs = torch.randint(
            0, 2, (steps,), generator=torch.Generator().manual_seed(0)
        )
        found = []
        for part in range(2):
            step = torch.zeros_like(x)
            which = (torch.arange(steps) // 3) % 2 == part
            step[size:] = ((2 * signs - 1) * which).to(x)
            one = float(J(step).norm()) / math.sqrt(max(int(which.sum()), 1))
            found.append(seen / one if one > 0 and seen > 0 else 1.0)
        self.unit = tuple(u * f for u, f in zip(self.unit, found, strict=True))

    def split(self, x: torch.Tensor):
        """The image, the rotations and the shifts of a vector of unknowns."""
        steps = x[self.size :].real.to("cpu", torch.float64)
        return (x[: self.size].reshape(self.encoding.ishape), *self._poses(steps))

    def _poses(self, steps: torch.Tensor):
        steps = steps.reshape(-1, 6)
        steps = torch.cat([steps.new_zeros((1, 6)), steps])
        turn = self.rotations @ _turning(steps[:, :3] * self.unit[0])
        return turn, self.shifts + steps[:, 3:] * self.unit[1]

    def _within(self, y: torch.Tensor):
        """The same fit by what the data are in front of the transform along the
        lines, which keeps all distances: the lines alone, not the grid."""
        encoding = self.encoding
        if encoding.traj is not None:
            return self, y
        still = encoding._still is None
        rest = encoding._place() if still else encoding._from_lines()
        return _JointLines(self), rest.H(y)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        image, *poses = self.split(x.detach())
        return self.encoding.posed(*poses)(image)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def _evaluate_and_linearize(self, x: torch.Tensor):
        x = x.detach()
        image, *poses = self.split(x)
        if self.encoding._still is not None:
            seen, J = self._by_passes(image, x[self.size :].real)
            if self.encoding.traj is not None:
                return seen, J
            rest = self.encoding._from_lines()
            return rest(seen), rest @ J
        seen, J = self._by_samples(image, x[self.size :].real)
        if self.encoding.traj is not None:
            return seen, J
        rest = self.encoding._place()
        return rest(seen), rest @ J

    def _by_samples(self, image: torch.Tensor, steps: torch.Tensor):
        """The samples and their derivative where the coils move."""
        encoding, steps = self.encoding, steps.to("cpu", torch.float64)
        by = []  # by every shot's own six numbers
        for i in range(6):
            one = torch.zeros(encoding.shots - 1, 6, dtype=torch.float64)
            one[:, i] = 1

            def poses(steps):
                turn, move = self._poses(steps)
                return torch.cat([turn, move[..., None]], -1)

            by.append(_jvp(poses, (steps,), (one.reshape(-1),)))
        poses = self._poses(steps)
        still = encoding._turned_samples(*poses)
        return still(image), _SampledJacobian(
            encoding, still, image, poses, torch.stack(by, -1), self._columns
        )

    def _by_passes(self, image: torch.Tensor, steps: torch.Tensor):
        """The lines and their derivative, in front of the transform along them,
        which cancels in ``J.N``."""
        encoding = self.encoding
        steps = steps.to("cpu", torch.float64)

        def passes(steps):
            given = self._poses(steps)
            return shear_passes(*given, encoding.grid, encoding.voxel_size)

        # Every shot's numbers by its own six: (shots - 1, 5, 3, 6).
        by = []
        for i in range(6):
            one = torch.zeros(encoding.shots - 1, 6, dtype=torch.float64)
            one[:, i] = 1
            by.append(_jvp(passes, (steps,), (one.reshape(-1),))[1:])
        lines = encoding._still._posed(passes(steps), None)
        return lines(image), _PoseJacobian(
            lines, image, torch.stack(by, -1), self._columns
        )

    def __repr__(self) -> str:
        return f"JointPoses({self.encoding!r})"


class _JointLines(NonlinearOperator):
    """``JointPoses`` onto the lines of all shots: still positions along them, or
    with coils that move their samples."""

    def __init__(self, whole: JointPoses) -> None:
        self.whole, self.ishape = whole, whole.ishape
        encoding = whole.encoding
        lines = encoding.maps.shape[0], len(encoding._lines), encoding.grid[-1]
        self.oshape = lines

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        encoding, (image, *poses) = self.whole.encoding, self.whole.split(x.detach())
        if encoding._still is None:
            return encoding._turned_samples(*poses)(image)
        passes = shear_passes(*poses, encoding.grid, encoding.voxel_size)
        return encoding._still._posed(passes, None)(image)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def _evaluate_and_linearize(self, x: torch.Tensor):
        whole, x = self.whole, x.detach()
        image = x[: whole.size].reshape(whole.encoding.ishape)
        made = whole._by_samples if whole.encoding._still is None else whole._by_passes
        return made(image, x[whole.size :].real)


def _jvp(function, at, tangents):
    import torch.autograd.forward_ad as fwAD

    # An operator's kernels run where PyTorch has both modes switched off.
    with torch.enable_grad(), fwAD._set_fwd_grad_enabled(True), fwAD.dual_level():
        out = function(
            *(fwAD.make_dual(a, t) for a, t in zip(at, tangents, strict=True))
        )
        return fwAD.unpack_dual(out).tangent
