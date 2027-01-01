"""Derivatives by the sequence: the simulation backwards.

``signal`` is ``mr.EPGSequence``'s signal as a function PyTorch differentiates
backward, by the flip angles, phases and timings of the train and by the
tissue, and ``derivatives`` is the same for the signal's derivatives by the
tissue, which is what the design of a sequence for precision needs.

One sweep back through the train (``runtime/epg_adjoint.h``, from BlochSim's
``_layout_real_vjp.hpp``) gives the gradient by everything at once, at a cost
that does not grow with the number of pulses.  It is by the rows of the
tables; ``Train`` knows which of the user's numbers each row was made from.
"""

from __future__ import annotations

import ctypes
import functools
import math
import os
import sys

import torch

from ._autograd import Once
from ._call import call, record_stream
from ._epg import (
    CODES,
    DRIVEN,
    NAMES,
    PAIRS,
    PER_PULSE,
    POOL_KERNELS,
    POOLED,
    PROPERTIES,
    Tables,
    _complete,
    _launches,
    driven_rows,
    epg_form,
    kernel_wrt,
    lapses,
    simulate,
    simulation_kind,
)
from ._epg_profile import (
    _borrow,
    _check_cotangent,
    _check_maps,
    _check_profile,
    _profile_input,
)
from ._links import PER_ROW, PER_SAMPLE, Links
from ._pools import (
    POOL_PROPERTIES,
    back_to_tissue,
    carried,
    completed,
    entries_of,
    operators_and_rates,
    operators_with_rates,
    pools_held,
    pools_kind,
    saturated,
    uniform_t2,
)
from ._runtime import adjoint_library, card_hint, kernel
from ._settling import PLAYINGS, differentiable, steady
from ._stream import _SETTINGS, free_memory

#: The properties the kernel has gradients by, in its order.
TISSUE = ("T1", "T2", "B1", "B0", "inv_efficiency", "D", "velocity")
GROUPS = 64  # partial sums on a CPU, whatever the number of threads
IN_CACHE = 1 << 20  # bytes of states kept per thread before rows are replayed
AT_ONCE = 1 << 27  # bytes of states kept on a card: at 24 orders more was slower (A40)
SETTLING = 1 << 26  # bytes that trains played until they settle work in at once


class _Problem(ctypes.Structure):
    """Mirrors ``Problem`` in runtime/epg_adjoint.h."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("row_ints", "row_values")),
        *((n, ctypes.c_void_p) for n in ("sample_ints", "sample_times", "factors")),
        ("tissue", ctypes.c_void_p * len(TISSUE)),
        ("direction", ctypes.c_void_p * len(TISSUE)),
        *((n, ctypes.c_void_p) for n in ("cotangent", "cotangent_direction")),
        *((n, ctypes.c_void_p) for n in ("by_tissue", "by_train", "profile")),
        *((n, ctypes.c_void_p) for n in ("trajectory", "exchange")),
        *((n, ctypes.c_void_p) for n in ("exchange_direction", "by_exchange")),
        *((n, ctypes.c_void_p) for n in ("shims", "by_shims")),
        *((n, ctypes.c_void_p) for n in ("lines", "lines_direction")),
        *((n, ctypes.c_int64) for n in ("rows", "samples", "coefficients", "outputs")),
        *((n, ctypes.c_int64) for n in ("states", "voxels", "stretch", "knots")),
        *((n, ctypes.c_int64) for n in ("intervals", "wide", "driven")),
        *((n, ctypes.c_int32) for n in ("projected", "sets", "pools", "semisolid")),
        *((n, ctypes.c_int32) for n in ("int_width", "value_width", "sample_width")),
        ("time_width", ctypes.c_int32),
        ("winding", ctypes.c_float),
        ("washout", ctypes.c_float),
    ]


def adjoint(
    tables: Tables,
    tissue: dict[str, torch.Tensor],
    cotangent: torch.Tensor,
    direction: dict[str, torch.Tensor] | None = None,
    change: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The gradient of ``Re <cotangent, signal>`` by the tables, ``(entries,)``
    summed over the voxels, and by each property of the tissue, ``(V,)``.

    With a ``direction`` in the tissue, the derivative of that gradient along
    it, while the cotangent moves along ``change``."""
    if tables.profile is not None and cotangent.device.type == "cpu":
        reads = (cotangent, change, *(direction or {}).values())
        with _borrow(tables, tissue, reads):
            return _profile_adjoint(tables, tissue, cotangent, direction, change)
    return _profile_adjoint(tables, tissue, cotangent, direction, change)


def _profile_adjoint(tables, tissue, cotangent, direction, change):
    if tables.profile is not None and tables.profile.shape[0] > 1:
        places = tables.across_slice()  # the signal is their mean
        parts = [adjoint(t, tissue, cotangent, direction, change) for t in places]
        return _sum(parts, 1 / len(places))
    if tables.lengths is not None:
        return _pooled(tables, tissue, cotangent, direction, change)
    return _sweep(tables, tissue, cotangent, direction, change)


def _sum(parts, scale: float = 1.0):
    trains, tissues = zip(*parts, strict=True)
    names = {n for t in tissues for n in t}
    return sum(trains) * scale, {
        n: sum(t[n] for t in tissues if n in t) * scale for n in names
    }


def _pooled(tables, tissue, cotangent, direction, change):
    """``adjoint`` for pools that exchange: by the operators of the intervals,
    and from those by the tissue, a bounded number of voxels at a time."""
    letters, bound = carried(tissue)
    t2 = uniform_t2(tissue.get("bound_T2")) if bound else None
    moves = bool({"D", "velocity", DRIVEN[0]} & set(tissue))
    letters, semisolid, _ = pools_held(letters, bound, moves)
    pools, lengths = 1 + len(letters), tables.lengths
    entries = entries_of(letters, semisolid)
    # The operators and the gradient by them, and the derivatives of both.
    each = 4 * 2 * entries * (2 + len(lengths)) * (1 if direction is None else 2)
    step = max(64, POOLED[cotangent.device.type] // each // 64 * 64)
    parts = []
    for v in range(0, cotangent.shape[-1], step):
        c = slice(v, v + step)
        some = {k: t[c] for k, t in tissue.items()}
        full = completed(some, letters, semisolid)
        moved = None if direction is None else {k: t[c] for k, t in direction.items()}
        value, slope = operators_and_rates(full, lengths, letters, semisolid, moved)
        width = 1 + (direction is not None)
        by_exchange = torch.zeros(
            (width, *value.shape), dtype=torch.float32, device=value.device
        )
        maps = {k: t for k, t in some.items() if k in (*TISSUE[2:], *PER_PULSE)}
        ways = {k: t for k, t in (moved or {}).items() if k in TISSUE[2:]}
        lines = None
        if bound:
            b0 = some.get("B0", torch.zeros_like(some["T1"]))
            read = saturated(b0, tables.bands, t2, bound)[:, :, 0]
            line, slope_of_line = (
                x.transpose(0, 1).flatten(0, 1) for x in (read[:2], read[1:])
            )
            lines = line, slope_of_line * ways["B0"] if "B0" in ways else None
        by_train, by = _sweep(
            tables,
            maps,
            cotangent[..., c].contiguous(),
            None if direction is None else ways,
            None if change is None else change[..., c].contiguous(),
            pools=(pools, semisolid, value, slope, by_exchange, lines),
        )
        out = back_to_tissue(full, lengths, letters, semisolid, by_exchange, moved)
        parts.append((by_train, {**out, **by}))
    trains, tissues = zip(*parts, strict=True)
    return sum(trains), {k: torch.cat([t[k] for t in tissues]) for k in tissues[0]}


def _sweep(tables, tissue, cotangent, direction, change, pools=None):
    """One call of the module.  With ``pools`` the tissue holds only the maps
    that act on a pulse."""
    device, voxels = cotangent.device, cotangent.shape[-1]
    _check_cotangent(cotangent, tables.samples, voxels, device=device)
    if change is not None:
        _check_cotangent(change, tables.samples, voxels, device=device)
    lib = adjoint_library(device.type)
    if lib is None:
        raise NotImplementedError(
            f"derivatives by the sequence have no module for {device.type}"
            f"{card_hint(device.type)}"
        )
    dual = direction is not None
    parts = 1 + dual
    pi, pv, si, st, f = tables.on(device, None)
    rows, samples, states = pi.shape[0], si.shape[0], tables.states

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(torch.float32).resolve_neg().contiguous()

    held = {n: flat(t) for n, t in tissue.items() if n not in PER_PULSE}
    moved = {n: flat(t) for n, t in (direction or {}).items()}
    _check_maps(
        (t for maps in (held, moved) for name, t in maps.items() if name in TISSUE),
        voxels,
        device,
    )
    v = cotangent.detach().resolve_conj().resolve_neg().contiguous()
    dv = (
        None
        if change is None
        else (change.detach().resolve_conj().resolve_neg().contiguous())
    )
    by_tissue = torch.empty(
        (parts, len(TISSUE), voxels), dtype=torch.float32, device=device
    )
    p = _Problem(pi.data_ptr(), pv.data_ptr(), si.data_ptr(), st.data_ptr())
    p.factors = f.data_ptr()
    for i, name in enumerate(TISSUE):
        p.tissue[i] = held[name].data_ptr() if name in held else None
        p.direction[i] = moved[name].data_ptr() if name in moved else None
    p.cotangent = v.data_ptr()
    p.cotangent_direction = None if dv is None else dv.data_ptr()
    p.by_tissue = by_tissue.data_ptr()
    p.rows, p.samples, p.coefficients, p.outputs = rows, samples, 1, samples
    p.states, p.voxels, p.sets = states, voxels, 1 + tables.phased
    p.time_width, p.winding = st.shape[1], tables.winding
    p.washout = tables.washout
    shims = None
    if DRIVEN[0] in tissue:
        shims, alone = driven_rows(tissue), tissue[DRIVEN[0]].shape[1]
        p.driven = shims.shape[0] // 3
        by_shims = torch.zeros(
            (parts, 3 * p.driven, voxels), dtype=torch.float32, device=device
        )
        p.shims, p.by_shims = shims.data_ptr(), by_shims.data_ptr()
    if tables.profile is not None:
        shapes = tables.profile_on(device)
        _check_profile(
            *((pi, pv), shapes, held.get("B1"), voxels, shims, pools is not None),
            native=True,
            device=device,
            rows=tables.pulse_ints,
        )
        if "B1" in moved:
            tangent = _profile_input(
                moved["B1"], 1, torch.float32, "B1 tangent", device=device
            )
            if tangent.numel() != voxels:
                raise ValueError("EPG B1 tangent size must match voxel count")
        p.profile, p.knots = shapes.data_ptr(), shapes.shape[1]
    elif pools is not None:
        raise ValueError("EPG adjoint with pools requires a profile")
    p.int_width, p.value_width, p.sample_width = pi.shape[1], pv.shape[1], si.shape[1]
    numbers = 3 * p.sets
    if pools is not None:
        p.pools, p.semisolid, value, slope, by_exchange, lines = pools
        if lines is not None:
            lines = [None if t is None else t.contiguous() for t in lines]
            # absorbed() uses two successive rows for each shape.
            for line in lines:
                if line is None:
                    continue
                _profile_input(line, 2, torch.float32, "absorption", device=device)
                if (
                    line.shape != (2 * shapes.shape[0], voxels)
                    or line.shape[0] >= 2**31
                ):
                    raise ValueError("EPG absorption table does not match profile")
            p.lines = lines[0].data_ptr()
            p.lines_direction = None if lines[1] is None else lines[1].data_ptr()
        p.exchange, p.by_exchange = value.data_ptr(), by_exchange.data_ptr()
        p.exchange_direction = None if slope is None else slope.data_ptr()
        p.intervals, p.wide = value.shape[0], value.shape[2]
        numbers = p.sets * (3 * p.pools + p.semisolid)
    entries = rows * PER_ROW + samples * PER_SAMPLE
    if device.type == "cpu":
        whole = rows * numbers * states * 64 * parts
        p.stretch = rows if whole <= IN_CACHE else math.isqrt(rows - 1) + 1
        groups = min(GROUPS, -(-voxels // 16))
        sums = torch.zeros((groups, entries, parts), dtype=torch.float64, device=device)
        p.by_train = sums.data_ptr()
        lib.mrlang_cpu_epg_adjoint(
            ctypes.byref(p), groups, int(dual), torch.get_num_threads()
        )
    else:
        if states > 64:
            raise NotImplementedError(
                f"{states} orders: derivatives by the sequence keep at most 64 "
                "on a card"
            )
        p.stretch = math.isqrt(rows - 1) + 1
        kept = (-(-rows // p.stretch) + p.stretch) * numbers * states * parts * 4
        room = _SETTINGS.get().budget
        if room is None:
            room = free_memory(device) * (1 - _SETTINGS.get().headroom) / 2
        room = int(min(AT_ONCE, room))
        at_once = max(128, min(voxels + 127, room // kept) // 128 * 128)
        slots = torch.empty(at_once * kept // 4, dtype=torch.float32, device=device)
        sums = torch.zeros(
            (at_once // 32, entries, parts), dtype=torch.float64, device=device
        )
        p.trajectory, p.by_train = slots.data_ptr(), sums.data_ptr()
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            record_stream(
                stream, pi, pv, si, st, f, *held.values(), *moved.values(), v, dv, shims
            )
            if tables.profile is not None:
                record_stream(stream, shapes)
            if pools is not None:
                record_stream(stream, value, slope, by_exchange, *(lines or ()))
            if lib.mrlang_cuda_epg_adjoint(
                ctypes.byref(p), at_once, int(dual), stream.cuda_stream
            ):
                raise RuntimeError("a CUDA launch of the adjoint simulation failed")
    by = {n: by_tissue[-1, i] for i, n in enumerate(TISSUE) if n in held}
    if p.driven:
        for i, name in enumerate(DRIVEN):
            by[name] = by_shims[-1, i : 3 * alone : 3].mT
        if PAIRS in tissue:
            pairs = by_shims[-1, 3 * alone :].unflatten(0, (-1, 6))
            by[PAIRS] = pairs[:, :5].flatten(0, 1).mT
    return sums.sum(0)[:, -1], by


#: Numbers a generated kernel gives a gradient by, per pulse and per sample.
PER_PULSE_BACK, PER_SAMPLE_BACK = 7, 4
VECTOR = 16  # voxels that a processor takes at once, at most
#: Where a voxel has a thread of its own, and room for so many orders in it.
ONE_BY_ONE, CAPACITIES = ("cuda",), (12, 24, 64)
WARP, BLOCK = 32, 128  # threads that add up together; that are launched together

#: The derivatives by the tissue whose own gradients come from one sweep, per
#: class of kernels: numbers as in ``_epg.DERIVATIVES``.
_OTHERS = (2, 3, 4)
BACK = {
    "": ((), (0, 1), (0, 1, 2)),
    "field": ((), (0, 1), _OTHERS),
    "diffusion": ((), (0, 1), (6,), _OTHERS),
    "flow+diffusion": ((), (0, 1), (6, 9), _OTHERS),
    "pools": ((), (7, 8), _OTHERS),
    "pools+flow+diffusion+shims": ((), (7, 8), (6, 9), _OTHERS),
    "profile": ((), (0, 1), _OTHERS),
    # Any of these effects: one class, as it is rare and slices are slow.
    "profile+flow+diffusion+shims": ((), (0, 1), (6, 9), _OTHERS),
}


def catalog(device: str) -> list[tuple[str, bool]]:
    """The kernels of the way back, as ``tools/build_kernels.py`` lists them."""
    kinds = [(kind, sets) for kind, sets in BACK.items() if "pools" not in kind]
    for effects, held in POOL_KERNELS.items():
        kinds += [(pools + effects, BACK["pools" + effects]) for pools in held]
    forms = []
    for kind, sets in kinds:
        for phased in (True,) if kind else (False, True):
            for capacity in CAPACITIES if device in ONE_BY_ONE else (0,):
                for wrt in sets:
                    how = (wrt, True, phased, False, capacity, kind)
                    forms.append((epg_form(*how, back=True), False))
    return forms


def _back(tables, tissue, cotangent, names=()):
    """``adjoint`` by the compiler's kernels; for the signal and its derivatives
    by the properties ``names`` at once, ``cotangent`` being ``(samples, 1 +
    len(names), V)``."""
    if tables.profile is not None and tables.profile.shape[0] > 1:
        places = tables.across_slice()  # the signal is their mean
        parts = [_back(t, tissue, cotangent, names) for t in places]
        return _sum(parts, 1 / len(places))
    shims = DRIVEN[0] in tissue
    wide = shims or bool({"D", "velocity"} & set(tissue))
    if tables.lengths is not None:
        letters, bound = carried(tissue)
        letters, semisolid, wide = pools_held(letters, bound, wide)
        held = letters, bound, semisolid, wide
        return _back_through_pools(tables, tissue, cotangent, names, held)
    if tables.profile is not None:
        kind = "profile" + "+flow+diffusion+shims" * wide
    elif "velocity" in tissue:
        kind = "flow+diffusion"
    elif "D" in tissue:
        kind = "diffusion"
    else:
        kind = "field" * bool({"B0", "inv_efficiency"} & set(tissue))
    wrt = tuple(CODES[n] for n in names)
    parts = []
    for some in kernel_wrt(wrt, kind, BACK[kind]):
        here = [NAMES[k] for k in some]
        # The signal itself rides along with the first.
        first = cotangent[:, 0] if not parts else None
        taken = _taken(cotangent, names, here, first)
        parts.append(_generated(tables, tissue, taken, kind, some))
        names = tuple(None if n in here else n for n in names)
    return _sum(parts)


def _taken(cotangent, names, here, first) -> torch.Tensor:
    """The columns of a cotangent for a kernel with derivatives by ``here``:
    zero for what is not in ``names``, and for the signal without ``first``."""
    zero = torch.zeros_like(cotangent[:, 0])
    columns = [
        cotangent[:, 1 + names.index(n)] if n is not None and n in names else zero
        for n in here
    ]
    return torch.stack([zero if first is None else first, *columns], 1)


def _back_through_pools(tables, tissue, cotangent, names, held):
    """``_back`` for pools that exchange: by the operators of the intervals, and
    from those by the tissue, a bounded number of voxels at a time."""
    letters, bound, semisolid, moves = held
    t2 = uniform_t2(tissue.get("bound_T2")) if bound else None
    pools, lengths = 1 + len(letters), tables.lengths
    entries = entries_of(letters, semisolid)
    kind = "+flow+diffusion+shims" * moves
    launches = _launches(names, "flow", (_OTHERS, (6, 9)))
    most = 3 if any(7 in kwrt for kwrt, _ in launches) else 1
    # The operators and the gradient by them.
    each = 4 * 2 * most * entries * (2 + len(lengths))
    step = max(64, POOLED[cotangent.device.type] // each // 64 * 64)
    others = max(len(kwrt) for kwrt, _ in launches)
    step = min(step, _at_once(tables, cotangent.device, pools, semisolid, others))
    form = pools_kind(letters, semisolid) + kind
    out = []
    for v in range(0, cotangent.shape[-1], step):
        c = slice(v, v + step)
        some = {k: t[c] for k, t in tissue.items()}
        full = completed(some, letters, semisolid)
        maps = {k: t for k, t in some.items() if k in (*TISSUE[2:], *PER_PULSE)}
        one, zero = torch.ones_like(some["T1"]), torch.zeros_like(some["T1"])
        # Of each pulse that saturates: the line, its slope and the slope's own.
        lines = zero.expand(3 * len(tables.bands), -1)
        if t2 is not None:
            read = saturated(some.get("B0", zero), tables.bands, t2, bound)
            lines = read[:2].transpose(0, 1).flatten(0, 2)
            lines = torch.cat([lines, read[2].flatten(0, 1)])
        parts = []
        for kwrt, by in launches:
            inside = by if 7 in kwrt else ()
            ways = [{} if n is None else {n: one} for n in inside]
            table = operators_with_rates(full, lengths, letters, semisolid, ways)
            first = cotangent[:, 0, c] if not parts else None
            taken = _taken(cotangent[..., c], names, by, first)
            grad = torch.zeros_like(table)
            by_train, got = _generated(
                tables, maps, taken, form, kwrt, (pools, semisolid, table, grad, lines)
            )
            own, *moved = grad.split(entries, 1)
            back = functools.partial(back_to_tissue, full, lengths, letters, semisolid)
            if ways:
                # The gradient by a derivative is the derivative of the gradient.
                pairs = [(moved[0], own), (moved[1], torch.zeros_like(own))]
                here = _sum(
                    [
                        (0.0, back(torch.stack(pair), way))
                        for pair, way in zip(pairs, ways, strict=True)
                        if way
                    ]
                )[1]
            else:
                here = back(own[None])
            parts.append((by_train, {**here, **got}))
        out.append(_sum(parts))
    return _joined(out)


def _joined(parts):
    """The gradients of voxels that follow each other."""
    trains, tissues = zip(*parts, strict=True)
    return sum(trains), {k: torch.cat([t[k] for t in tissues]) for k in tissues[0]}


def _numbers(tables, pools, semisolid, others) -> int:
    """How many describe a voxel's states with ``others`` derivatives of them."""
    each = (1 + tables.phased) * (3 * pools + semisolid) * tables.states
    return each * (1 + others)


def _at_once(tables, device, pools, semisolid, others) -> int:
    """How many voxels' states a card has room to keep on the way."""
    if device.type not in ONE_BY_ONE:
        return sys.maxsize
    rows = tables.pulse_ints.shape[0]
    stretch = math.isqrt(rows - 1) + 1
    slots = (rows - 1) // stretch + 1 + stretch
    kept = slots * _numbers(tables, pools, semisolid, others) * 4
    room = AT_ONCE
    if device.type == "cuda":
        settings = _SETTINGS.get()
        free = settings.budget
        if free is None:
            free = free_memory(device) * (1 - settings.headroom) / 2
        room = min(room, free)
    return max(BLOCK, int(room) // kept // BLOCK * BLOCK)


def _generated(tables, tissue, cotangent, kind, wrt=(), pools=None):
    """One sweep back by a kernel of the compiler's: ``mri.epg`` with ``back``.
    With ``pools`` the tissue holds only the maps that act on a pulse."""
    device, voxels = cotangent.device, cotangent.shape[-1]
    _check_cotangent(cotangent, tables.samples, voxels, 1 + len(wrt), device)
    step = _at_once(tables, device, *(pools or (1, False))[:2], len(wrt))
    if voxels > step:
        parts = []
        for v in range(0, voxels, step):
            c = slice(v, v + step)
            some = {k: t[c] for k, t in tissue.items()}
            parts.append(_generated(tables, some, cotangent[..., c], kind, wrt))
        return _joined(parts)
    shims = DRIVEN[0] in tissue
    count, semisolid, exchange, by_exchange, lines = pools or (1, False, *[None] * 3)
    maps = _complete({"B1": None, **tissue}, (2,), kind, device, voxels)
    if pools:
        maps |= {n: maps["B1"] for n in ("T1", "T2")}  # which are not read
    alone = device.type in ONE_BY_ONE
    capacity = 0
    if alone:
        capacity = next((c for c in CAPACITIES if tables.states <= c), None)
        if capacity is None:
            raise NotImplementedError(
                f"{tables.states} orders: derivatives by the sequence keep at most "
                f"{CAPACITIES[-1]} on a card"
            )
    form = epg_form(wrt, True, tables.phased, False, capacity, kind, back=True)
    fn = kernel(form, False, device.type)
    if fn is None:
        raise RuntimeError("no compiled kernel for the gradient by this train")
    table = tables.on(device, None)
    rows, samples = table[0].shape[0], table[2].shape[0]
    names = ("T1", "T2", "B1") + (("B0", "inv_efficiency", "T2prime") if kind else ())
    names += ("D",) * ("diffusion" in kind) + ("velocity",) * ("flow" in kind)
    given = [maps[n].detach().to(torch.float32) for n in names]
    _check_maps(given, voxels, device)
    if tables.profile is not None:
        profile = tables.profile_on(device)
        given.append(profile)
    driven = by_shims = None
    if "shims" in kind:
        driven = driven_rows(maps)
        by_shims = torch.zeros_like(driven)
        given.append(driven)
    if tables.profile is not None:
        _check_profile(
            *(table, profile, given[2], voxels, driven, pools is not None),
            device=device,
            rows=tables.pulse_ints,
        )
    if pools:
        given += [exchange.contiguous(), lines.contiguous()]
    numbers = _numbers(tables, count, semisolid, len(wrt))
    entries = rows * PER_PULSE_BACK + samples * PER_SAMPLE_BACK
    by_tissue = torch.empty((len(TISSUE), voxels), dtype=torch.float32, device=device)
    v = torch.view_as_real(cotangent.detach().resolve_conj().resolve_neg()).flatten(-2)
    given += [tables.states, v[:, 0].contiguous()]
    if wrt:
        one = torch.ones(voxels, dtype=torch.float32, device=device)
        given += [one, one, one.expand(len(wrt), -1), v[:, 1:].contiguous()]
    out = [by_shims] if by_shims is not None else []
    out += [by_exchange] if pools else []
    if alone:
        stretch = math.isqrt(rows - 1) + 1
        slots = (rows - 1) // stretch + 1 + stretch
        blocks = -(-voxels // BLOCK) * BLOCK
        kept = torch.empty(
            (slots * numbers, blocks), dtype=torch.float32, device=device
        )
        shape = (blocks // (WARP if device.type == "cuda" else 1), entries)
        sums = torch.zeros(shape, dtype=torch.float64, device=device)
    else:
        whole = rows * numbers * VECTOR * 4
        stretch = rows if whole <= IN_CACHE else math.isqrt(rows - 1) + 1
        slots = (rows - 1) // stretch + 1 + stretch
        groups = min(GROUPS, -(-voxels // VECTOR))
        sums = torch.zeros((groups, entries), dtype=torch.float64, device=device)
        threads = min(groups, torch.get_num_threads())
        kept = torch.empty(
            (threads, slots * numbers * VECTOR), dtype=torch.float32, device=device
        )
    if device.type == "cuda":
        record_stream(torch.cuda.current_stream(device), *table, *given, *out)
    call(fn, *table, *given, sums, by_tissue, kept, stretch, *out, kind=device.type)

    pulses, times = sums.sum(0).split(
        [rows * PER_PULSE_BACK, samples * PER_SAMPLE_BACK]
    )
    pulses, times = pulses.view(rows, -1), times.view(samples, -1)
    # An order's winding and what flows out both go with the interval.
    turn = 2 * math.pi
    pulses[:, 0] += pulses[:, 5] * (tables.winding / turn)
    pulses[:, 0] += pulses[:, 6] * tables.washout
    times[:, 0] += times[:, 3] * tables.washout
    pulses[:, 4] /= turn
    times[:, 2] /= turn
    by_train = torch.cat(
        [pulses[:, :PER_ROW].flatten(), times[:, :PER_SAMPLE].flatten()]
    )
    by = {n: by_tissue[i] for i, n in enumerate(TISSUE) if n in tissue}
    if shims:
        alone = 3 * tissue[DRIVEN[0]].shape[1]
        drive, cos, sin = by_shims[:alone].unflatten(0, (-1, 3)).unbind(1)
        turns = driven[:alone].unflatten(0, (-1, 3))
        by[DRIVEN[0]] = drive.mT
        by[DRIVEN[1]] = (sin * turns[:, 1] - cos * turns[:, 2]).mT
        if PAIRS in tissue:
            pairs = by_shims[alone:].unflatten(0, (-1, 6))
            by[PAIRS] = pairs[:, :5].flatten(0, 1).mT
    return by_train, by


def _columns(samples, names, voxels, device) -> torch.Tensor:
    """Room for the signal and its derivatives, which the kernels write in
    place."""
    shape = (samples, 1 + len(names), voxels)
    return torch.empty(shape, dtype=torch.complex64, device=device)


def _reordered(y, order, names):
    if order != tuple(names):
        y[:, 1:] = y[:, [1 + order.index(n) for n in names]]
    return y


class _Signal(Once):
    """The signal and, for the properties in ``names``, its derivatives, of
    unit amplitude, as a function of the train's numbers and the tissue."""

    @staticmethod
    def forward(ctx, numbers, tables, properties, names, *maps):
        ctx.tables, ctx.properties, ctx.names = tables, properties, names
        ctx.save_for_backward(*maps)
        tissue = dict(zip(properties, maps, strict=True))
        voxels = maps[0].shape[0]
        y = _columns(tables.samples, names, voxels, maps[0].device)
        if not names:
            simulate(tables, tissue, y[:, 0])
            return y[:, 0]
        one = torch.ones((len(names), voxels), dtype=torch.float32, device=y.device)
        order = tuple(sorted(names, key=PROPERTIES.index))
        simulate(tables, tissue, y[:, 0], wrt=order, chain=one, jacobian=y[:, 1:])
        return _reordered(y, order, names)

    @staticmethod
    def backward(ctx, grad):
        maps = ctx.saved_tensors
        tissue = dict(zip(ctx.properties, maps, strict=True))
        tables = ctx.tables
        # Dipolar order is only in the compiler's kernels.
        if os.environ.get("MRLANG_BACK") or "bound_T1D" in tissue:
            whole = grad if ctx.names else grad[:, None]
            by_train, by_tissue = _back(tables, tissue, whole, ctx.names)
        elif not ctx.names:
            by_train, by_tissue = adjoint(tables, tissue, grad)
        else:
            parts = []
            for i, name in enumerate(ctx.names):
                # The gradient of <v, ds/dx> is the derivative of <v, s>'s by
                # x; that of the signal itself rides along with the first.
                one = {name: torch.ones_like(tissue[name])}
                change = grad[:, 0] if i == 0 else None
                parts.append(adjoint(tables, tissue, grad[:, 1 + i], one, change))
            by_train, by_tissue = _sum(parts)
        numbers = None
        if ctx.needs_input_grad[0]:
            numbers = tables.links.gather(
                by_train.cpu(), tables.pulse_ints.shape[0], tables.samples
            )
        out = [by_tissue.get(n) for n in ctx.properties]
        return numbers, None, None, None, *out


class _Settled(Once):
    """``_Signal`` of the last of infinitely many playings (``_settling``)."""

    @staticmethod
    def forward(ctx, numbers, sequence, properties, names, *maps):
        ctx.sequence, ctx.properties, ctx.names = sequence, properties, names
        ctx.save_for_backward(numbers, *maps)
        kind, device = simulation_kind(properties), maps[0].device
        tables = functools.partial(sequence.playings_for, kind)
        voxels, samples = maps[0].shape[0], tables(1).samples
        y = _columns(samples, names, voxels, device)
        order = tuple(sorted(names, key=PROPERTIES.index))
        more = {}
        if names:
            one = torch.ones((len(names), voxels), dtype=torch.float32, device=device)
            unit = torch.ones(voxels, dtype=y.dtype, device=device)
            more = dict(wrt=order, chain=one, amplitude=unit, jacobian=y[:, 1:])
        tissue = dict(zip(properties, maps, strict=True))
        room = _room(device)
        ctx.took = steady(
            tables,
            sequence.duration,
            sequence.receiver,
            tissue,
            y[:, 0],
            room=room,
            **more,
        )
        return _reordered(y, order, names) if names else y[:, 0]

    @staticmethod
    def backward(ctx, grad):
        # Simulated again, some voxels at a time: every playing is held.
        numbers, *maps = ctx.saved_tensors
        sequence, properties, names = ctx.sequence, ctx.properties, ctx.names
        tables = functools.partial(sequence.playings_to_differentiate, properties)
        grad = grad if names else grad[:, None]
        voxels, threads = maps[0].shape[0], torch.get_num_threads()
        # Two columns of the transform in double, and about 13 / 2 of each.
        held = PLAYINGS[-1] * grad.shape[0] * grad.shape[1] * 16 * 2 * 7
        whole = 16 * threads if grad.device.type == "cpu" else 128
        step = max(whole, _room(grad.device) // held // whole * whole)
        by_numbers = torch.zeros_like(numbers)
        by_maps = [torch.empty_like(m) for m in maps]
        for v in range(0, voxels, step):
            c = slice(v, v + step)
            with torch.enable_grad():
                some = [m[c].detach().requires_grad_() for m in maps]
                train = numbers.detach().requires_grad_()

                def run(t, train=train, some=some):
                    y = _Signal.apply(train, t, properties, names, *some)
                    return y if names else y[:, None]

                y = differentiable(
                    tables,
                    ctx.took,
                    sequence.receiver,
                    run,
                    len(names),
                )
            by_train, *by_some = torch.autograd.grad(
                y, (train, *some), grad[..., c], allow_unused=True
            )
            if by_train is not None:
                by_numbers += by_train
            for to, g in zip(by_maps, by_some, strict=True):
                to[c] = g
        return by_numbers, None, None, None, *by_maps


def _room(device: torch.device) -> int:
    """Bytes to work in at once."""
    settings = _SETTINGS.get()
    room = settings.budget
    if room is None:
        room = free_memory(device) * (1 - settings.headroom) / 8
    return int(min(SETTLING, room))


def signal(sequence, tissue: dict[str, torch.Tensor], names=()) -> torch.Tensor:
    """``(samples, V)``, or ``(samples, 1 + len(names), V)`` with derivatives,
    for unit amplitude.  ``tissue`` holds tensors ``(V,)`` in mrlang's units."""
    if "T2prime" in tissue:
        return _spread(sequence, dict(tissue), tuple(names))
    others = sorted(set(tissue) - {*TISSUE, *POOL_PROPERTIES, *PER_PULSE})
    if others:
        raise NotImplementedError(
            f"no derivatives by the sequence for tissue with {', '.join(others)}"
        )
    if "bound_T2" in names:
        raise ValueError("bound_T2 sizes one lineshape for all voxels: no derivative")
    properties = (*TISSUE, *POOL_PROPERTIES, *PER_PULSE)
    properties = tuple(n for n in properties if n in tissue)
    maps = [tissue[n].contiguous() for n in properties]
    if sequence.settles:
        numbers = Links(sequence.train().leaves).values()
        return _Settled.apply(numbers, sequence, properties, tuple(names), *maps)
    tables = sequence.tables_to_differentiate(properties)
    return _Signal.apply(tables.links.values(), tables, properties, tuple(names), *maps)


def _spread(sequence, tissue: dict[str, torch.Tensor], names: tuple) -> torch.Tensor:
    """``signal`` with a spread of the field.  It damps every sample by how
    long that has gone unrefocused (BlochSim, ``_epg_kernels.hpp``) and does
    not reach the states, so the sweep runs without it."""
    rate = 1e3 / tissue.pop("T2prime")
    others = tuple(n for n in names if n != "T2prime")
    train = sequence.train().repeat(2) if sequence.settles else sequence.played()
    numbers = Links(train.leaves).values()
    time = lapses(train.events, numbers).abs().to(rate.device, torch.float32)
    still = signal(sequence, tissue, others)
    if not names:
        return still * torch.exp(-time[:, None] * rate)
    y = still[:, None] if not others else still
    y = y * torch.exp(-time[:, None] * rate)[:, None]
    if "T2prime" not in names:
        return y
    slope = y[:, :1] * (time[:, None] * rate**2 * 1e-3)[:, None]
    columns = {n: y[:, 1 + i : 2 + i] for i, n in enumerate(others)}
    columns["T2prime"] = slope
    return torch.cat([y[:, :1], *(columns[n] for n in names)], 1)
