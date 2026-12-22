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
import math

import torch

from ._epg import PROPERTIES, Tables, simulate
from ._links import PER_ROW, PER_SAMPLE
from ._runtime import adjoint_library
from ._stream import _SETTINGS, free_memory

#: The properties the kernel has gradients by, in its order.
TISSUE = ("T1", "T2", "B1", "B0", "inv_efficiency", "D")
GROUPS = 64  # partial sums on a CPU, whatever the number of threads
IN_CACHE = 1 << 20  # bytes of states kept per thread before rows are replayed
AT_ONCE = 1 << 28  # bytes of states kept on a card


class _Problem(ctypes.Structure):
    """Mirrors ``Problem`` in runtime/epg_adjoint.h."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("row_ints", "row_values")),
        *((n, ctypes.c_void_p) for n in ("sample_ints", "sample_times", "factors")),
        ("tissue", ctypes.c_void_p * len(TISSUE)),
        ("direction", ctypes.c_void_p * len(TISSUE)),
        *((n, ctypes.c_void_p) for n in ("cotangent", "cotangent_direction")),
        *((n, ctypes.c_void_p) for n in ("by_tissue", "by_train", "profile")),
        ("trajectory", ctypes.c_void_p),
        *((n, ctypes.c_int64) for n in ("rows", "samples", "coefficients", "outputs")),
        *((n, ctypes.c_int64) for n in ("states", "voxels", "stretch", "knots")),
        ("projected", ctypes.c_int32),
        ("sets", ctypes.c_int32),
    ]


def adjoint(
    tables: Tables,
    tissue: dict[str, torch.Tensor],
    cotangent: torch.Tensor,
    direction: dict[str, torch.Tensor] | None = None,
    change: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of ``Re <cotangent, signal>`` by the tables and tissue:
    ``(entries,)`` summed over the voxels, and ``(len(TISSUE), V)``.

    With a ``direction`` in the tissue, the derivative of that gradient along
    it, while the cotangent moves along ``change``."""
    if tables.profile is not None and tables.profile.shape[0] > 1:
        places = tables.across_slice()  # the signal is their mean
        parts = [adjoint(t, tissue, cotangent, direction, change) for t in places]
        return tuple(sum(p) / len(places) for p in zip(*parts, strict=True))
    device, voxels = cotangent.device, cotangent.shape[-1]
    lib = adjoint_library(device.type)
    if lib is None:
        raise NotImplementedError(
            f"derivatives by the sequence have no module for {device.type}"
        )
    dual = direction is not None
    parts = 1 + dual
    pi, pv, si, st, f = tables.on(device, None)
    rows, samples, states = pi.shape[0], si.shape[0], tables.states

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(torch.float32).contiguous()

    held = {n: flat(t) for n, t in tissue.items()}
    moved = {n: flat(t) for n, t in (direction or {}).items()}
    v = cotangent.detach().resolve_conj().resolve_neg().contiguous()
    dv = None if change is None else change.detach().resolve_conj().contiguous()
    by_tissue = torch.empty((parts, len(TISSUE), voxels), device=device)
    p = _Problem(pi.data_ptr(), pv.data_ptr(), si.data_ptr(), st.data_ptr())
    p.factors = f.data_ptr()
    for i, name in enumerate(TISSUE):
        p.tissue[i] = held[name].data_ptr() if name in held else None
        p.direction[i] = moved[name].data_ptr() if name in moved else None
    p.cotangent = v.data_ptr()
    p.cotangent_direction = None if dv is None else dv.data_ptr()
    p.by_tissue = by_tissue.data_ptr()
    p.rows, p.samples, p.coefficients, p.outputs = rows, samples, 1, samples
    if tables.profile is not None:
        shapes = tables.profile_on(device)
        p.profile, p.knots = shapes.data_ptr(), shapes.shape[1]
    p.states, p.voxels, p.sets = states, voxels, 1 + tables.phased
    entries = rows * PER_ROW + samples * PER_SAMPLE
    if device.type == "cpu":
        whole = rows * 3 * p.sets * states * 64 * parts
        p.stretch = rows if whole <= IN_CACHE else math.isqrt(rows - 1) + 1
        groups = min(GROUPS, voxels)
        sums = torch.zeros((groups, entries, parts), dtype=torch.float64)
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
        kept = (-(-rows // p.stretch) + p.stretch) * 3 * p.sets * states * parts * 4
        room = _SETTINGS.get().budget
        if room is None:
            room = free_memory(device) * (1 - _SETTINGS.get().headroom) / 2
        room = int(min(AT_ONCE, room))
        at_once = max(128, min(voxels + 127, room // kept) // 128 * 128)
        slots = torch.empty(at_once * kept // 4, device=device)
        sums = torch.zeros(
            (at_once // 32, entries, parts), dtype=torch.float64, device=device
        )
        p.trajectory, p.by_train = slots.data_ptr(), sums.data_ptr()
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream().cuda_stream
            if lib.mrlang_cuda_epg_adjoint(ctypes.byref(p), at_once, int(dual), stream):
                raise RuntimeError("a CUDA launch of the adjoint simulation failed")
    return sums.sum(0)[:, -1], by_tissue[-1]


class _Signal(torch.autograd.Function):
    """The signal and, for the properties in ``names``, its derivatives, of
    unit amplitude, as a function of the train's numbers and the tissue."""

    @staticmethod
    def forward(ctx, numbers, sequence, properties, names, *maps):
        ctx.sequence, ctx.properties, ctx.names = sequence, properties, names
        ctx.save_for_backward(*maps)
        tissue = dict(zip(properties, maps, strict=True))
        tables = sequence.tables_to_differentiate(properties)
        voxels = maps[0].shape[0]
        y = torch.empty(
            (tables.samples, voxels), dtype=torch.complex64, device=maps[0].device
        )
        if not names:
            simulate(tables, tissue, y)
            return y
        J = y.new_empty((tables.samples, len(names), voxels))
        one = torch.ones((len(names), voxels), device=y.device)
        order = tuple(sorted(names, key=PROPERTIES.index))
        simulate(tables, tissue, y, wrt=order, chain=one, jacobian=J)
        return torch.cat([y[:, None], J[:, [order.index(n) for n in names]]], 1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        maps = ctx.saved_tensors
        tissue = dict(zip(ctx.properties, maps, strict=True))
        tables = ctx.sequence.tables_to_differentiate(ctx.properties)
        if not ctx.names:
            by_train, by_tissue = adjoint(tables, tissue, grad)
        else:
            by_train = by_tissue = 0
            for i, name in enumerate(ctx.names):
                # The gradient of <v, ds/dx> is the derivative of <v, s>'s by
                # x; that of the signal itself rides along with the first.
                one = {name: torch.ones_like(tissue[name])}
                change = grad[:, 0] if i == 0 else None
                parts = adjoint(tables, tissue, grad[:, 1 + i], one, change)
                by_train, by_tissue = by_train + parts[0], by_tissue + parts[1]
        numbers = None
        if ctx.needs_input_grad[0]:
            numbers = tables.links.gather(
                by_train.cpu(), tables.pulse_ints.shape[0], tables.samples
            )
        out = [by_tissue[TISSUE.index(n)] for n in ctx.properties]
        return numbers, None, None, None, *out


def signal(sequence, tissue: dict[str, torch.Tensor], names=()) -> torch.Tensor:
    """``(samples, V)``, or ``(samples, 1 + len(names), V)`` with derivatives,
    for unit amplitude.  ``tissue`` holds tensors ``(V,)`` in mrlang's units."""
    others = sorted(set(tissue) - set(TISSUE))
    if others:
        raise NotImplementedError(
            f"no derivatives by the sequence for tissue with {', '.join(others)}"
        )
    properties = tuple(n for n in TISSUE if n in tissue)
    tables = sequence.tables_to_differentiate(properties)
    maps = [tissue[n].contiguous() for n in properties]
    return _Signal.apply(
        tables.links.values(), sequence, properties, tuple(names), *maps
    )
