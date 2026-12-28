"""Index-only interface to the native whole-readout rule (indexed_lines.h).

A sampled prefix of phase coordinates commutes with the readout FFT. The
existing acquired-line kernel transforms maps and image along the phase axes
without ever storing the coil images. The remaining transform acts only on
the acquired lines. Unsupported products retain their original schedule.
"""

from __future__ import annotations

import math

import torch

from . import _choices, _runtime, _stream
from ._call import extension
from ._linop import FFT, Coils, Multiply, _Adjoint, _Compose, as_given
from ._sampled import Lines, Sampled
from ._shape import Reshape


def _table(S):
    """Native canonicalization; no arithmetic on the index table in Python."""
    place = S._table[0].to(device="cpu").contiguous()
    w = S.weights
    if w is not None:
        w = w.to(device="cpu", dtype=torch.complex64).resolve_conj().resolve_neg()
        w = w.contiguous()
    tail = math.prod(S.spatial[S.d : -1])
    at = torch.empty(place.numel() * tail, dtype=torch.int32, device="cpu")
    by = torch.empty(at.shape, dtype=torch.complex64, device="cpu")
    return place, w, tail, at, by


def _canonical(S, F, nz, ny):
    place, w, tail, at, by = _table(S)
    if not extension().indexed_lines_table(
        nz,
        ny,
        place.numel(),
        tail,
        F.centered,
        place.data_ptr(),
        0 if w is None else w.data_ptr(),
        at.data_ptr(),
        by.data_ptr(),
    ):
        return None
    return at, by


def _core(C, at, by):
    """The phase-transform product, possibly with an inserted singleton z axis."""
    shape = (1, *C.ishape) if len(C.ishape) == 2 else C.ishape
    maps = C
    if len(C.ishape) == 2:
        # A view of the existing storage, not another set of maps. The line
        # ABI has two phase dimensions, even when one has length one.
        maps = _stream._clone(
            C,
            ishape=shape,
            oshape=(C.oshape[0], *shape),
            weights=as_given(C).unsqueeze(1),
            _ones=(),
            _shared=(),
            _constant=(),
        )
    phase = FFT(maps.oshape, axes=(1, 2), centred=False)
    return _Compose([Lines(at, by, maps.oshape), phase, maps], simple=True)


def _match(factors):
    """A forward triplet or its adjoint; ignore unrelated encodings."""
    if len(factors) != 3:
        return None
    S, F, C = factors
    back = isinstance(C, Sampled) and C.adjoint
    if back:
        if not isinstance(S, _Adjoint) or not isinstance(F, _Adjoint):
            return None
        S, F, C = C.H, F.op, S.op
    if (
        type(S) is not Sampled
        or S.adjoint
        or S.basis is not None
        or hasattr(S, "_live")
        or getattr(S, "_refilled", False)
        or (
            S.weights is not None
            and S.weights.dtype not in (torch.float32, torch.complex64)
        )
        or len(S.spatial) not in (2, 3)
        or S.d >= len(S.spatial)
        or type(F) is not FFT
        or F._forward is not None
        or F.axes != tuple(range(1, len(S.spatial) + 1))
        or type(C) not in (Multiply, Coils)
        or hasattr(C, "_live")
        or getattr(C, "_refilled", False)
        or getattr(C, "_rounded", False)
        or C.ishape != S.spatial
        or C.oshape != S.ishape
        or len(S.batch) != 1
        or C._ones
        or C._constant
        or S._table[0].dtype != torch.int32
    ):
        return None
    maps = as_given(C)
    if maps.dtype != (torch.bfloat16 if C.pairs else torch.complex64):
        return None
    if tuple(maps.shape) != (*C.oshape, *((2,) if C.pairs else ())):
        return None
    return S, F, C, back


def stand_in(op, device):
    if device.type not in ("cpu", "cuda"):
        return None
    found = _match(op._factors())
    if found is None:
        return None
    S, F, C, back = found
    resident = as_given(C).device
    if resident.type != device.type or (
        device.index is not None and resident.index != device.index
    ):
        # The existing slab machinery is the better schedule for maps which
        # are not resident on the arithmetic device.
        return None
    nz, ny, nx = (1, *S.spatial) if len(S.spatial) == 2 else S.spatial
    if device.type == "cuda" and not _runtime.transforms(ny):
        return None
    ext = extension()
    place, reached, _, _ = S._table
    tail = math.prod(S.spatial[S.d : -1])
    size = nz, ny, nx, S.batch[0], place.numel(), tail, reached.numel()
    on_card = device.type == "cuda"
    threads, budget = torch.get_num_threads(), _stream.budget(device)
    if not ext.indexed_lines_admit(*size, on_card, threads, budget):
        return None
    if on_card and not ext.indexed_lines_pays(
        *size, back, _choices._numbers(_choices.machine(device))
    ):
        return None
    table = _canonical(S, F, nz, ny)
    if table is None:
        return None
    # Made on the processor; the kernel reads it where the maps are.
    core = _core(C, *(t.to(resident) for t in table))
    readout = FFT(core.oshape, axes=-1, centred=F.centered)
    parts = [readout, core]
    if readout.oshape != S.oshape:
        parts.insert(0, Reshape(S.oshape, readout.oshape))
    if core.ishape != C.ishape:
        parts.append(Reshape(core.ishape, C.ishape))
    if back:
        parts = [p.H for p in reversed(parts)]
        core = core.H
    if not _runtime.line_kernel(core, device):
        return None
    core._in_lines = core._whole = True
    from . import _apply, _layout

    # Check before keeping an explicit multi-step plan: older catalogs may
    # not include all ranks of the separate readout transform.
    if not _apply._there(readout.H if back else readout, device, torch.complex64):
        return None
    # Do not let the generic cut heuristic replace the acquired-line pass
    # with a full coil grid. The native admission above counts its scratch.
    made = _layout._in_steps(*parts, device=device)
    made._whole = made._in_lines = True
    made._short_why = "sampled phase encodes before the readout FFT"
    return made
