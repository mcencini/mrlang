"""Balanced trains whose pulses repeat, with one matrix a period
(``runtime/repeats.h``): an inversion and a thousand equal pulses take the
magnetization through a period's matrix and not through every part of every
pulse, at each position across the slice.
"""

from __future__ import annotations

import ctypes

import torch

from ._call import record_stream
from ._epg_profile import (
    _check_forward,
    _check_maps,
    _check_profile,
    _check_rows,
    _profile_input,
    _profile_pulses,
    _separate,
)
from ._runtime import repeats_library

#: Flags of a row that change what it does (LowerEPG.cpp); the others say that
#: a number is not the previous row's.
_FIXED, _SPOIL, _INVERT, _ARRAY = 4, 16, 32, 64
_ACTS = _FIXED | _SPOIL | _INVERT | _ARRAY
#: Rows in a period and its samples, on a card in registers.
_LONGEST, _SAMPLES = 128, 4
#: The tissue it knows, in the order of the kernel, and how many derivatives by
#: it one launch takes.
_TISSUE = ("T1", "T2", "B1", "B0", "inv_efficiency")
_DERIVATIVES = 3
#: Of a temporal basis, that a card's thread has room for.
COEFFICIENTS = 8
#: Of how many rows the matrices must take the place, as a share of the train.
_WORTH = 0.5


class _Problem(ctypes.Structure):
    """``Problem`` in runtime/repeats.h."""

    _fields_ = [
        *[
            (n, ctypes.c_void_p)
            for n in "row_ints row_values sample_ints sample_times factors rotations "
            "profile T1 T2 B1 B0 inv_efficiency amplitude chain signal jacobian".split()
        ],
        *[
            (n, ctypes.c_int64)
            for n in "signal_row jacobian_row jacobian_column rows samples columns "
            "outputs positions shapes knots voxels start period repeats".split()
        ],
        *[
            (n, ctypes.c_int32)
            for n in "row_width value_width time_width projected lapses sampled "
            "derivatives".split()
        ],
        ("wrt", ctypes.c_int32 * 3),
    ]


def _period(tables) -> tuple[int, int, int, int] | None:
    """The first row of what repeats, how many rows it has, how often it comes
    and how many samples it has; None where that is not most of the train."""
    ints, values = tables.pulse_ints, tables.pulse_values
    if tables.profile is not None:
        _profile_pulses((ints, values))
    counts = ints[:, 2] - ints[:, 4]
    acts = torch.stack([ints[:, 0] & _ACTS, ints[:, 1], counts], 1)
    acts = torch.cat([acts, ints[:, 5:]], 1)
    # The times of a row's sample, as numbers of the row: at most one.
    if int(counts.max()) > 1:
        return None
    at = ints[:, 4].long().clamp(max=len(tables.sample_times) - 1)
    times = torch.where(counts > 0, tables.sample_times.T[:, at], 0.0)
    _, acts = torch.unique(acts, dim=0, return_inverse=True)
    # To a nanosecond and a billionth of a radian: sums of waits are rounded.
    numbers = torch.cat([values, times.T], 1).double().mul(1e9).round() + 0.0
    _, numbers = torch.unique(numbers, dim=0, return_inverse=True)
    rows = acts * (int(numbers.max()) + 1) + numbers
    n, best = len(rows), None
    for period in range(1, min(_LONGEST, n // 2) + 1):
        breaks = torch.nonzero(rows[period:] != rows[:-period]).flatten()
        ends = torch.cat([torch.tensor([-1]), breaks, torch.tensor([n - period])])
        runs = ends[1:] - ends[:-1] - 1
        i = int(runs.argmax())
        start, repeats = int(ends[i]) + 1, int(runs[i]) // period + 1
        sampled = int(counts[start : start + period].sum())
        if not 0 < sampled <= _SAMPLES:
            continue
        saved = period * repeats - 4 * period
        if best is None or saved > best[0]:
            best = saved, start, period, repeats, sampled
    if best is None or best[0] < _WORTH * n:
        return None
    return best[1:]


def _rotations(ints, values, profile) -> torch.Tensor:
    """``(positions, last, 9)``: the rotation of (Mx, My, Mz) by each row's
    pulse, from the pairs in ``tables.profile`` as epg_adjoint.h reads them."""
    ints, values, profile = ints.long(), values.double(), profile.double()
    place = (values[:, 1] * values[:, 8]).clamp(0, profile.shape[2] - 1)
    knot = place.floor().clamp(max=profile.shape[2] - 2).long()
    u, step = place - knot, 1 / values[:, 8]
    near, far = profile[:, ints[:, 5], knot], profile[:, ints[:, 5], knot + 1]
    h01 = 3 * u**2 - 2 * u**3
    h10, h11 = (u**3 - 2 * u**2 + u) * step, (u**3 - u**2) * step
    w = (1 - h01)[:, None] * near[..., :4] + h01[:, None] * far[..., :4]
    w = w + h10[:, None] * near[..., 4:] + h11[:, None] * far[..., 4:]
    a = torch.complex(w[..., 0], w[..., 1])
    b = torch.complex(w[..., 2], w[..., 3]) * torch.complex(values[:, 5], -values[:, 6])
    aa, bb, ab, cross = a * a, b * b, a * b, a.conj() * b
    M = [aa.real - bb.real, aa.imag + bb.imag, -2 * ab.real]
    M += [bb.imag - aa.imag, aa.real + bb.real, 2 * ab.imag]
    M += [2 * cross.real, -2 * cross.imag, a.abs() ** 2 - b.abs() ** 2]
    return torch.stack(M, -1).float().contiguous()


def _stamp(t):
    """Retain the identity and a mutation witness, never a bare id."""
    if type(t) is torch.Tensor and not t.is_inference():
        return t, t._version
    return t, t.detach().clone()


def _unchanged(t, stamp):
    old, witness = stamp
    if old is not t:
        return False
    if isinstance(witness, int):
        return t._version == witness
    return torch.equal(t, witness)


def refresh(tables):
    """Invalidate pulse artifacts on all targets when host sources change."""
    prior = tables.__dict__.get("_inputs")
    present = tables.profile is not None and tables.profile.device.type == "cpu"
    if not present and prior is None:
        return
    inputs = (
        tables.pulse_ints,
        tables.pulse_values,
        tables.sample_ints,
        tables.sample_times,
        tables.factors,
        tables.profile,
    )
    schema = tables.states, tables.parts, tables.lengths is None, tables.bands
    if prior is not None:
        if (
            present
            and prior[0] == schema
            and all(
                _unchanged(t, stamp) for t, stamp in zip(inputs, prior[1], strict=True)
            )
            and all(t._version == version for t, version in tables._column_copies)
            and all(
                t._version == version
                for t, version in tables.__dict__.get("_copies", ())
            )
        ):
            return
        # A slice may share dictionaries with its parent. Replace the
        # containers locally so another live view keeps its own entries.
        tables._on, tables._kept, tables._column_copies = {}, [], []
        for key in ("_repeats", "_profiles", "_across", "_copies"):
            tables.__dict__.pop(key, None)
    if present:
        _check_rows(tables)
        tables._inputs = schema, tuple(_stamp(t) for t in inputs)
    else:
        tables.__dict__.pop("_inputs", None)


def period_of(tables) -> tuple[int, int, int, int] | None:
    """``_period`` of a balanced train of one part, kept with it."""
    refresh(tables)
    kept = tables.__dict__.setdefault("_repeats", {})
    if "period" not in kept:
        kept["period"] = None
        balanced = tables.states == 1 and tables.lengths is None
        on_resonance = all(f == 0 for bands in tables.bands for f, _ in bands)
        balanced = balanced and tables.parts == 1 and on_resonance
        if balanced and not bool(tables.sample_ints[:, 1].any()):
            kept["period"] = _period(tables)
    return kept["period"]


def _made(tables, device, basis, b1, voxels, check=None):
    """Check inputs before either Python interpolation or C++ lookup."""
    fixed = tables.on(device, basis)
    if "_repeats" not in tables.__dict__ and period_of(tables) is None:
        raise ValueError("EPG pulse rows no longer repeat")
    kept = tables.__dict__["_repeats"]
    if device.type == "cpu":
        profile = (
            kept[device][1] if device in kept else tables.profile_on(device, whole=True)
        )
        _check_profile(
            fixed,
            profile,
            b1,
            voxels,
            None,
            False,
            whole=True,
            native=True,
            repeat_check=check,
        )
        start, period, repeats, _ = kept["period"]
        rows = fixed[0].shape[0]
        if start < 0 or period < 1 or repeats < 1 or start + period * repeats > rows:
            raise ValueError("EPG period outside pulse rows")
        rotations = kept[device][0] if device in kept else None
        if b1 is None:
            if rotations is not None and rotations.shape != (profile.shape[0], rows, 9):
                raise ValueError("EPG rotations do not match profile and pulse count")
            if rotations is None or not _unchanged(rotations, kept["rotations"]):
                # Even in inference mode a private result can have a version
                # counter. No second copy of this position-by-row array.
                with torch.inference_mode(False), torch.no_grad():
                    rotations = _rotations(*fixed[:2], profile)
                kept["rotations"] = _stamp(rotations)
            _profile_input(rotations, 3, torch.float32, "rotations")
            if rotations.shape != (profile.shape[0], rows, 9):
                raise ValueError("EPG rotations do not match profile and pulse count")
        # With a B1 map the shortcut interpolates at each voxel. It never
        # reads the rotation table, so leave that allocation until needed.
        kept[device] = rotations, profile
    else:
        if device in kept:
            profile = kept[device][1]
        else:
            profile = tables.profile_on(device, whole=True)
        _check_profile(
            *(fixed, profile, b1, voxels, None, False),
            whole=True,
            native=True,
            device=device,
            rows=tables.pulse_ints,
        )
        if device not in kept:
            r = _rotations(tables.pulse_ints, tables.pulse_values, tables.profile)
            with torch.inference_mode(False), torch.no_grad():
                rotations = r.to(device)
            tables.__dict__.setdefault("_copies", []).append(
                (rotations, rotations._version)
            )
            kept[device] = rotations, profile
    return kept["period"], *kept[device], fixed


def outputs(fixed: tuple) -> tuple:
    """The tables of a basis in which every sample goes to one output, as when
    the spokes of several pulses make an image: with that output beside the
    sample, in the place of a column for each.  Others as they are, and whether
    they are projected."""
    factors = fixed[4]
    if "_mrlang_outputs" not in factors.__dict__:
        used = (factors != 0).any(-1).cpu()
        to = used.int().argmax(1)
        filled = torch.cummax(to, 0).values  # samples that go nowhere add zero
        alone = bool(
            (used.sum(1) <= 1).all() and (filled[used.any(1)] == to[used.any(1)]).all()
        )
        if alone and bool(used.any(0).all()):
            # These become native destination indices. Keep versioned
            # copies even in inference mode, without waiting on the device
            # to repeat the range check on subsequent uses.
            with torch.inference_mode(False), torch.no_grad():
                ints = fixed[2].clone()
                ints[:, 2] = filled.to(ints)
                each = torch.arange(len(filled), device=factors.device)
                own = factors[each, filled.to(factors.device)][:, None].contiguous()
            compact = (*fixed[:2], ints, fixed[3], own)
            factors._mrlang_outputs = compact, ints._version, own._version
        else:
            # Never keep a tuple containing factors on factors itself.
            factors._mrlang_outputs = None
    cached = factors._mrlang_outputs
    if cached is None:
        return fixed, True
    compact, indices, values = cached
    if compact[2]._version != indices or compact[4]._version != values:
        raise ValueError("invalid EPG compact sample cache")
    return compact, False


def simulated(
    tables, tissue, signal, basis, wrt, amplitude, chain, jacobian, checked=None
) -> bool:
    """``_epg.simulate`` for a balanced train that repeats; False where the
    train, or what is asked of it, is another."""
    given = {name: t for name, t in tissue.items() if t is not None}
    if not set(wrt) <= given.keys() <= set(_TISSUE):
        return False
    library = repeats_library(signal.device.type)
    if library is None or period_of(tables) is None:
        return False
    voxels, device = signal.shape[-1], signal.device
    keep = [
        given[n].to(torch.float32).contiguous() if n in given else None for n in _TISSUE
    ]
    if checked is None:
        checked = _check_forward(
            tables, tissue, signal, basis, wrt, amplitude, chain, jacobian
        )
    _check_maps(keep, voxels, device)
    check = library.profile_check if device.type == "cpu" else None
    found = _made(tables, device, basis, keep[_TISSUE.index("B1")], voxels, check)
    (start, period, repeats, sampled), rotations, profile, fixed = found
    fixed, projected = (fixed, False) if basis is None else outputs(fixed)
    # A basis may have been compacted into cached sample destinations.
    if projected and fixed[4].shape[1] != signal.shape[0]:
        raise ValueError("invalid EPG projected output count")
    if device.type == "cpu":
        first = int(fixed[0][start, 4])
        stop = int(fixed[0][start + period * repeats - 1, 2])
        if (
            not 1 <= sampled <= _SAMPLES
            or first < 0
            or stop > len(fixed[2])
            or first + sampled * repeats != stop
        ):
            raise ValueError("invalid EPG repeat sample count")
        if basis is not None and not projected:
            lo, hi = torch.aminmax(fixed[2][:, 2])
            if int(lo) < 0 or int(hi) >= signal.shape[0]:
                raise ValueError("invalid EPG repeat output index")
    _separate(checked, (fixed[2], fixed[4], rotations, profile), device)
    if device.type == "cuda" and fixed[4].shape[1] > COEFFICIENTS:
        return False
    keep.append(None if amplitude is None else amplitude.resolve_conj().contiguous())
    keep.append(chain.to(torch.float32).contiguous() if wrt else None)
    at = [
        None if t is None else t.data_ptr() for t in (*fixed, rotations, profile, *keep)
    ]
    stream = ()
    if device.type == "cuda":
        current = torch.cuda.current_stream(device)
        record_stream(current, *fixed, rotations, profile, *keep, signal, jacobian)
        stream = (current.cuda_stream,)
    run = getattr(library, f"mrlang_{device.type}_repeats")
    # A few derivatives at a time, each time with the signal.
    for first in range(0, max(len(wrt), 1), _DERIVATIVES):
        some = wrt[first : first + _DERIVATIVES]
        if some:
            at[-1] = keep[-1][first:].data_ptr()
        order = [_TISSUE.index(name) for name in some]
        problem = _Problem(
            *at,
            signal.data_ptr(),
            jacobian[:, first:].data_ptr() if some else None,
            *(signal.stride(0), *(jacobian.stride()[:2] if some else (0, 0))),
            *(fixed[0].shape[0], fixed[2].shape[0], fixed[4].shape[1], signal.shape[0]),
            *profile.shape[:3],
            *(voxels, start, period, repeats),
            *(fixed[0].shape[1], fixed[1].shape[1], fixed[3].shape[1]),
            *(projected, tables.analytic, sampled, len(some)),
            (ctypes.c_int32 * 3)(*order),
        )
        if run(ctypes.byref(problem), *stream):
            raise RuntimeError("the simulation of a train that repeats failed")
    return True
