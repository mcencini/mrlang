"""A private pointwise solve for one fixed dense Mix encoding."""

from __future__ import annotations

import ctypes
from typing import Literal

import torch

from . import _native, _stream
from ._autograd import live, tracked
from ._linop import Mix, _Adjoint, as_given


def _on_card(device):
    return device.type == "cuda"


def matrix_layout(weights):
    """One view per matrix, and its varying axes relative to the data end."""
    trailing = range(2 - weights.ndim, 0)
    varying = tuple(i for i in trailing if weights.stride(i) != 0)
    # Only structural broadcasts are shared. Do not compare values or
    # flatten a noncontiguous view, which can materialize all repetitions.
    index = tuple(slice(None) if i in varying else 0 for i in trailing)
    return weights[(slice(None), slice(None), *index)], varying


GIVEN, RHS, APPLIED, ROUNDED = range(4)  # ``Asked`` in runtime/small.h
_RANK = 8


class _Small(ctypes.Structure):
    """``Small`` in runtime/small.h."""

    _fields_ = [
        ("rows", ctypes.c_int64),
        ("cols", ctypes.c_int64),
        ("w", ctypes.c_void_p),
        ("complex", ctypes.c_int32),
        ("conj", ctypes.c_int32),
        ("row", ctypes.c_int64),
        ("col", ctypes.c_void_p),
        ("gain", ctypes.c_void_p),
        ("rank", ctypes.c_int64),
        ("shape", ctypes.c_int64 * _RANK),
        ("shared", ctypes.c_int64),
        ("w_by", ctypes.c_int64 * _RANK),
        ("in_by", ctypes.c_int64 * _RANK),
        ("out_by", ctypes.c_int64 * _RANK),
        ("input", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("in_at", ctypes.c_void_p),
        ("out_at", ctypes.c_void_p),
        ("turn", ctypes.c_void_p),
        ("copies", ctypes.c_void_p),
        ("count", ctypes.c_int64),
        ("lam", ctypes.c_double),
        ("divisor", ctypes.c_double),
        ("tol", ctypes.c_double),
        ("tile", ctypes.c_int64),
        ("asked", ctypes.c_int32),
        ("single", ctypes.c_int32),
    ]


#: By ``Count`` in runtime/small.h, the most telling first.
_WRONG = (
    (4, "nonfinite Mix matrix"),
    (5, "nonfinite Mix right side"),
    (3, "unsafe single-precision Gram or weak shift"),
    (2, "shifted Mix block failed Cholesky"),
    (0, "Mix block failed the original residual check"),
    (1, "single-precision local image error"),
)
_WEAK = 6


def _merged(places):
    """``places``, a (size, stride of the weights, of the input, of the output) per
    axis, with those that do not change the weights first, and in as few axes as say
    the same.  Also how many of these are shared."""
    out, shared = [], 0
    for alone in (True, False):
        first = len(out)
        for size, *by in (p for p in places if p[0] > 1 and (p[1] == 0) == alone):
            if len(out) > first and all(
                b == size * a for a, b in zip(by, out[-1][1:], strict=True)
            ):
                out[-1] = (out[-1][0] * size, *by)
            else:
                out.append((size, *by))
        if alone:
            shared = len(out)
    if len(out) > _RANK:
        raise ValueError(f"need at most {_RANK} separate axes")
    return out, shared


def solve_small(
    w,
    b,
    out,
    *,
    size,
    row,
    col,
    places,
    in_at,
    out_at,
    lam,
    tol,
    asked=GIVEN,
    conj=False,
    divisor=1,
    gain=None,
    turn=None,
    copies=None,
    tile=None,
    single=False,
):
    """Fill ``out`` with the solutions of the small systems that runtime/small.h
    describes, by the addresses of their entries in ``w``, ``b`` and ``out``.  None: the
    shift is too weak beside a matrix for a right side that is ``ROUNDED``."""
    places, shared = _merged(places)
    device = b.device
    on = [torch.tensor(at, device=device) for at in (col, in_at, out_at, copies or [0])]
    b = b.resolve_conj().resolve_neg()
    w = w.resolve_neg()
    if gain is not None:
        gain = gain.contiguous()  # one of all rows may stand for all
    small = _Small(
        *size,
        w.data_ptr(),
        w.is_complex(),
        conj != w.is_conj(),
        row,
        on[0].data_ptr(),
        None if gain is None else gain.data_ptr(),
        len(places),
        shared=shared,
        input=b.data_ptr(),
        output=out.data_ptr(),
        in_at=on[1].data_ptr(),
        out_at=on[2].data_ptr(),
        turn=None if turn is None else turn.data_ptr(),
        copies=on[3].data_ptr() if copies else None,
        count=len(copies or ()),
        lam=lam,
        divisor=divisor,
        tol=tol,
        asked=asked,
        single=single,
    )
    for name, values in zip(
        ("shape", "w_by", "in_by", "out_by"), zip(*places, strict=True), strict=False
    ):
        getattr(small, name)[: len(values)] = values
    pool = _native.Pool([b])
    counts = (ctypes.c_double * 7)()
    for weak in (False, True):
        small.tile = 1
        small.tile = _batch(small, weak, pool) if tile is None else tile
        _run(small, weak, pool, counts)
        for k, message in _WRONG:
            if counts[k]:
                raise FloatingPointError(message)
        if not counts[_WEAK]:
            break
        if asked == ROUNDED:
            return None
    return out


def _run(small, weak, pool, counts):
    size = _native._launch("small_room", pool, ctypes.byref(small), weak)
    room = torch.empty(size, dtype=torch.complex128, device=pool.device)
    at = ctypes.byref(small), room.data_ptr(), weak, counts
    _native._launch("small", pool, *at)


def _batch(small, weak, pool):
    """How many places work at once in memory of their own.  On a card as many as fit in
    the memory of the data beside them, or 16 MiB, within half of what is free."""
    if not _on_card(pool.device):
        return 1024
    need = 16 * max(1, _native._launch("small_room", pool, ctypes.byref(small), weak))
    most = max(pool.at(0).nbytes, 1 << 24)
    return max(1, min(most, _stream.budget(pool.device) // 2) // need)


def shifted(
    encoding: Mix | _Adjoint,
    b: torch.Tensor,
    *,
    lam: float,
    tol: float = 1e-5,
    tile: int | None = None,
    normal_divisor: int = 1,
    row_gain: torch.Tensor | None = None,
    project: Literal["rhs", "solution"] | None = None,
    single: bool = False,
) -> torch.Tensor:
    """Solve (A* A + lam I) x = b, each block in complex128, by runtime/small.h.

    With single=True the Gram matrix and its factor are in complex64, for projected
    right sides only, with checks of their own.

    For alias groups divide A* A by normal_divisor in both equations,
    leaving the projection itself unscaled. Optional row_gain G replaces
    the Gram by (G A)* (G A) while projecting with the original A.
    With project="rhs" solve against A* b instead. With project="solution"
    return A x and check its shifted normal equation against A b.
    Round only the returned vector. For these two least-squares cases,
    blocks whose shift is small relative to their Gram are solved from the
    singular values of G A. Treat directions below their roundoff scale as null.
    At most tile blocks have memory of their own at once, which those of up to
    eight unknowns need only where many vectors share a matrix. Check each complex64
    answer against the original local equation at relative tolerance tol.
    No iterative fallback.
    """
    if (
        isinstance(normal_divisor, bool)
        or not isinstance(normal_divisor, int)
        or normal_divisor < 1
    ):
        raise ValueError("need a positive integer normal divisor")
    if single and project != "rhs":
        raise ValueError("single precision requires projected data")
    adjoint = type(encoding) is _Adjoint
    if adjoint:
        encoding = encoding.op
    if type(encoding) is not Mix:  # noqa: E721
        raise TypeError("expected a Mix encoding")
    encoding._renew()
    domain, codomain = encoding.ishape, encoding.oshape
    if adjoint:
        domain, codomain = codomain, domain
    shape = codomain if project == "rhs" else domain
    if (
        encoding.packed
        or encoding.places is not None
        or encoding.runs
        or encoding.mirrored
        or getattr(encoding, "_rewritten", False)
    ):
        raise ValueError("need a fixed dense uncompressed Mix")
    bounds = torch.finfo(torch.float32)
    if type(lam) not in (int, float) or not bounds.tiny <= lam <= bounds.max:
        raise ValueError("need a positive normal-range FP32 shift")
    if type(tol) not in (int, float) or not 0 < tol < 1:
        raise ValueError("relative tolerance must be between zero and one")
    if tile is not None and (
        isinstance(tile, bool) or not isinstance(tile, int) or tile < 1
    ):
        raise ValueError("need a positive integer tile")
    w = as_given(encoding)
    if tuple(b.shape) != shape or not b.numel() or not w.numel():
        raise ValueError("need a nonempty right side matching the input shape")
    if live(encoding) or tracked(w) or tracked(b):
        raise ValueError("need fixed inputs")
    if (
        w.dtype not in (torch.float32, torch.complex64)
        or b.dtype != torch.complex64
        or any(t.layout != torch.strided for t in (w, b))
        or w.device != b.device
        or b.device.type not in ("cpu", "cuda")
    ):
        raise ValueError("need FP32 weights beside a complex64 right side")

    if row_gain is not None:
        if (
            row_gain.shape != (codomain[encoding.axis],)
            or row_gain.device != b.device
            or row_gain.dtype != torch.float64
            or tracked(row_gain)
            or not bool((torch.isfinite(row_gain) & (row_gain > 0)).all())
        ):
            raise ValueError("need fixed positive gains for each row")

    axis = encoding.axis % len(domain)
    result = b.new_empty(codomain if project == "solution" else domain)
    outputs, inputs = w.stride()[:2]
    rows, cols = w.shape[:2]
    if adjoint:
        outputs, inputs, rows, cols = inputs, outputs, cols, rows
    # The weights vary along the last axes of the data, if at all.
    lead = b.ndim - (w.ndim - 2)
    places = [
        (n, w.stride(k - lead + 2) if k >= lead else 0, b.stride(k), result.stride(k))
        for k, n in enumerate(b.shape)
        if k != axis
    ]
    return solve_small(
        w,
        b,
        result,
        size=(rows, cols),
        row=outputs,
        col=[k * inputs for k in range(cols)],
        places=places,
        in_at=[k * b.stride(axis) for k in range(b.shape[axis])],
        out_at=[k * result.stride(axis) for k in range(result.shape[axis])],
        lam=lam,
        tol=tol,
        asked={None: GIVEN, "rhs": RHS, "solution": APPLIED}[project],
        conj=adjoint,
        divisor=normal_divisor,
        gain=row_gain,
        tile=tile,
        single=single,
    )
