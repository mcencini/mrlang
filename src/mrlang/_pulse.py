"""What a sampled RF pulse does to spins, with the gradient it is played with.

The operator of a pulse, for simulation and for pulse design: ``spinors`` gives
the rotation of each spin, ``play_pulse`` the magnetization.  Ported from
BlochSim's ``compose_spinor`` (``sequence/_transition.py``, ``_spinor_cpu.cpp``)
to ``runtime/pulse.h``, which adds the way back to the samples.
"""

from __future__ import annotations

import ctypes
import math

import torch

from ._autograd import Once
from ._call import record_stream
from ._runtime import card_hint, pulse_library
from .design import GAMMA

SEGMENT, WARP = 32, 32  # as in runtime/pulse.h and runtime/cuda/pulse.cu
ROOM = 1 << 27  # bytes the way back may use beside its results


class _Problem(ctypes.Structure):
    """Mirrors ``Problem`` in runtime/pulse.h."""

    _fields_ = [
        *(
            (n, ctypes.c_void_p)
            for n in "drive maps gradient places offset dwell keep start out by_out "
            "totals kept by_maps by_places by_offset by_keep by_start".split()
        ),
        *((n, ctypes.c_int64) for n in ("samples", "points", "first", "count")),
        *(
            (n, ctypes.c_int32)
            for n in ("channels", "magnetization", "backward", "padding")
        ),
    ]


def _launch(device, twice, **given) -> None:
    p = _Problem()
    for name, value in given.items():
        if isinstance(value, torch.Tensor):
            value = value.data_ptr()
        setattr(p, name, value)
    lib = pulse_library(device.type)
    if lib is None:
        raise NotImplementedError(
            f"pulses have no module for {device.type}{card_hint(device.type)}"
        )
    fn = getattr(lib, f"mrlang_{device.type}_pulse")
    if device.type == "cpu":
        failed = fn(ctypes.byref(p), twice)
    else:
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            record_stream(stream, *given.values())
            failed = fn(ctypes.byref(p), twice, stream.cuda_stream)
    if failed:
        raise RuntimeError("the simulation of the pulse failed")


def _room(kind, points, slots, numbers, like) -> tuple[int, int, int]:
    """For the way back: points at a time, partial sums, numbers kept."""
    if kind == "cpu":
        groups = torch.get_num_threads()
        return points, groups, groups * slots * 16
    each = slots * like.element_size() + 8 * numbers // WARP
    step = min(points, max(128, ROOM // each // 128 * 128))
    blocks = -(-step // 128)
    return step, 4 * blocks, slots * 128 * blocks


class _Play(Once):
    """``start (states, points)`` after the pulse.  All tensors are real, in
    the units of runtime/pulse.h, and all but ``drive`` and ``start`` may be
    None."""

    NAMES = "drive maps gradient places offset dwell keep start".split()

    @staticmethod
    def forward(ctx, *tensors):
        ctx.save_for_backward(*tensors)
        out = torch.empty_like(tensors[-1])
        given = _Play.problem(tensors)
        if out.numel():
            _launch(out.device, out.dtype == torch.float64, out=out, **given)
        return out

    @staticmethod
    def problem(tensors) -> dict:
        drive, start = tensors[0], tensors[-1]
        points = start.shape[1]
        if any(t is not None and t.dtype != start.dtype for t in tensors):
            raise TypeError("a pulse takes tensors of one precision")
        return dict(
            zip(_Play.NAMES, tensors, strict=True),
            samples=drive.shape[1],
            points=points,
            first=0,
            count=points,
            channels=drive.shape[0],
            magnetization=start.shape[0] == 3,
        )

    @staticmethod
    def backward(ctx, by_out):
        tensors = ctx.saved_tensors
        drive, start = tensors[0], tensors[-1]
        given = _Play.problem(tensors)
        device, points = start.device, start.shape[1]
        channels, samples, _ = drive.shape
        needed = dict(zip(_Play.NAMES, ctx.needs_input_grad, strict=True))
        by = {
            n: torch.zeros_like(t)
            for n, t in zip(_Play.NAMES, tensors, strict=True)
            if t is not None and needed[n] and n not in ("drive", "gradient", "dwell")
        }
        numbers = samples * (2 * channels + 4)
        slots = -(-samples // SEGMENT) * start.shape[0]
        by_samples = torch.zeros(numbers, dtype=torch.float64, device=device)
        if points:
            step, groups, kept = _room(device.type, points, slots, numbers, start)
            kept = torch.empty(kept, dtype=start.dtype, device=device)
            for first in range(0, points, step):
                totals = by_samples.new_zeros((groups, numbers))
                given.update(first=first, count=min(step, points - first))
                _launch(
                    device,
                    start.dtype == torch.float64,
                    **given,
                    by_out=by_out.resolve_neg().contiguous(),
                    totals=totals,
                    kept=kept,
                    backward=1,
                    **{f"by_{n}": t for n, t in by.items()},
                )
                by_samples += totals.sum(0)
        by_samples = by_samples.view(samples, -1).to(start.dtype)
        if needed["drive"]:
            by["drive"] = by_samples[:, :-4].unflatten(1, (channels, 2)).movedim(1, 0)
        if needed["gradient"]:
            by["gradient"] = by_samples[:, -4:-1]
        if needed["dwell"]:
            by["dwell"] = by_samples[:, -1]
        return tuple(by.get(n) for n in _Play.NAMES)


def _rotate(state, site, sample):
    """One sampled rotation as a voxel equation. Differentiate the
    equation itself, including the zero-field limit of both coefficients."""
    width = sample.shape[-1]
    *maps, px, py, pz, offset = site[..., :width].unbind(-1)
    decay = site[..., width:].unbind(-1) if site.shape[-1] > width else ()
    *drive, gx, gy, gz, dt = sample.unbind(-1)
    z = offset * dt + px * gx + py * gy + pz * gz
    x = y = 0
    for i in range(0, len(drive), 2):
        a, b = maps[i : i + 2]
        r, t = drive[i : i + 2]
        x = x + a * r - b * t
        y = y + a * t + b * r
    square = x * x + y * y + z * z
    small = square < 0.25
    angle = torch.where(small, 1.0, square).sqrt()
    # Entire functions of theta². Keep both branches finite at zero.
    t = torch.where(small, -0.25 * square, 0.0)
    cosine = 1 + t / 2 * (1 + t / 12 * (1 + t / 30 * (1 + t / 56)))
    scale = 0.5 * (1 + t / 6 * (1 + t / 20 * (1 + t / 42 * (1 + t / 72))))
    c = torch.where(small, cosine, torch.cos(0.5 * angle))
    k = torch.where(small, scale, torch.sin(0.5 * angle) / angle)
    x, y, z = k * x, k * y, k * z

    if state.shape[-1] == 4:
        # Real and imaginary parts of the two complex spinor entries.
        a, b, d, e = state.unbind(-1)
        return torch.stack(
            (
                c * a + z * b + y * d + x * e,
                c * b - z * a + x * d - y * e,
                c * d + z * e - y * a - x * b,
                c * e - z * d - x * a + y * b,
            ),
            -1,
        )

    def half(a, b, d):
        if not decay:
            return a, b, d
        e1, e2 = decay
        return e2 * a, e2 * b, 1 + e1 * (d - 1)

    def cross(a, b, d):
        return y * d - z * b, z * a - x * d, x * b - y * a

    m = half(*state.unbind(-1))
    v = cross(*m)
    w = cross(*v)
    moved = (a + 2 * (c * b + d) for a, b, d in zip(m, v, w, strict=True))
    return torch.stack(half(*moved), -1)


def _generated(drive, maps, gradient, positions, offset, dwell, keep, start):
    """FP32 comparison path. The default segmented handwritten sweep stays."""
    from ._formula import recurrence

    samples = drive.shape[1]
    points = start.shape[1]
    if maps is None:
        maps = start.new_tensor([1, 0]).expand(1, points, 2)
    if gradient is None:
        gradient = start.new_zeros(samples, 3)
        positions = start.new_zeros(3, points)
    if offset is None:
        offset = start.new_zeros(points)
    if dwell is None:
        dwell = start.new_ones(samples)
    fixed = [maps.transpose(1, 2).flatten(0, 1), positions, offset[None]]
    if keep is not None:
        fixed.append(keep)
    rows = torch.cat((drive.transpose(0, 1).flatten(1), gradient, dwell[:, None]), 1)
    return recurrence(_rotate, start, torch.cat(fixed), rows, group=4)


def _played(
    b1, dt, start, gradient, positions, off_resonance, maps, T1, T2, *, generated=False
):
    b1 = torch.as_tensor(b1)
    twice = b1.dtype in (torch.complex128, torch.float64)
    real = torch.float64 if twice else torch.float32
    device = b1.device
    b1 = b1.to(torch.complex128 if twice else torch.complex64)
    channels = b1.shape[0] if b1.ndim == 2 else 1
    b1 = b1.reshape(channels, -1)
    if maps is None:
        b1, channels = b1.sum(0, keepdim=True), 1

    def on(x):
        return torch.as_tensor(x, dtype=real, device=device).resolve_neg()

    counts = []
    if positions is not None:
        positions = on(positions)
        counts.append(positions.shape[0])
    if off_resonance is not None:
        off_resonance = on(off_resonance).reshape(-1)
        counts.append(off_resonance.shape[0])
    if maps is not None:
        maps = torch.as_tensor(maps, device=device).to(b1.dtype).reshape(channels, -1)
        counts.append(maps.shape[1])
    for x in (T1, T2):
        if x is not None:
            counts.append(torch.as_tensor(x).numel())
    if start is not None:
        start = on(start).reshape(-1, 3)
        counts.append(start.shape[0])
    points = max(counts, default=1) if 0 not in counts else 0
    if any(n not in (1, points) for n in counts):
        raise ValueError(f"spins do not match: {counts} positions, frequencies, ...")
    if (gradient is None) != (positions is None):
        raise ValueError("a gradient needs positions, and positions a gradient")
    dt = on(dt).reshape(-1)
    turn, dwell = 2 * math.pi * GAMMA * dt, None
    if turn.numel() not in (1, b1.shape[1]):
        raise ValueError(f"{turn.numel()} dwells for {b1.shape[1]} samples")
    if gradient is not None:
        gradient = on(gradient)
        if gradient.ndim not in (1, 2) or (
            gradient.ndim == 2 and gradient.shape[1] != 3
        ):
            raise ValueError("a gradient needs one or three components per sample")
        if gradient.ndim == 2 and (positions.ndim != 2 or positions.shape[1] != 3):
            raise ValueError("a three-axis gradient needs three coordinates per spin")
        if gradient.shape[0] != b1.shape[1]:
            raise ValueError(
                f"{gradient.shape[0]} samples of gradient, {b1.shape[1]} of RF"
            )
        if gradient.ndim == 1:
            if positions.ndim != 1:
                raise ValueError("a gradient of one axis takes positions along it")
            gradient, positions = (
                torch.nn.functional.pad(x[:, None], (0, 2))
                for x in (gradient, positions)
            )
        gradient = (gradient * turn.reshape(-1, 1)).contiguous()
        positions = positions.expand(points, 3).mT.contiguous()
    if off_resonance is not None:
        off_resonance = 2 * math.pi * off_resonance
        if dt.numel() == 1:
            off_resonance = dt * off_resonance
        else:
            dwell = dt.contiguous()
        off_resonance = off_resonance.expand(points).contiguous()
    if maps is not None:
        maps = torch.view_as_real(
            maps.expand(channels, points).resolve_conj().resolve_neg()
        )
        maps = maps.contiguous()
    drive = torch.view_as_real((b1 * turn).resolve_conj()).contiguous()
    keep = None
    if (T1 is not None or T2 is not None) and dt.numel() != 1:
        raise ValueError("relaxation takes one dwell for all samples")
    if T1 is not None or T2 is not None:
        # Half before the rotation of a sample and half after it.
        rows = [
            (
                torch.ones((), dtype=real, device=device)
                if x is None
                else torch.exp(-0.5e3 * dt / on(x).reshape(-1))
            ).expand(points)
            for x in (T1, T2)
        ]
        keep = torch.stack(rows)
    if start is None:
        start = drive.new_zeros((4, points))
        start[0] = 1
    else:
        start = start.expand(points, 3).mT.contiguous()
    play = _generated if generated else _Play.apply
    return play(drive, maps, gradient, positions, off_resonance, dwell, keep, start)


def spinors(
    b1, dt, *, gradient=None, positions=None, off_resonance=None, maps=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotation of each spin by a pulse, as its Cayley-Klein pair ``(a, b)``.

    From rest, ``Mxy = -2 conj(a b)`` and ``Mz = |a|^2 - |b|^2``; a refocusing
    pulse between crushers passes on ``b^2``.  Every sample is one rotation about
    the whole field, right-handed about ``(b1.real, b1.imag, gradient . position +
    off_resonance / gamma)``.

    Parameters
    ----------
    b1 : complex ``(samples,)`` or ``(channels, samples)``, in tesla
    dt : seconds per sample, one for all or one each
    gradient : ``(samples,)`` or ``(samples, 3)``, in T/m
    positions : ``(points,)`` or ``(points, 3)``, in m
    off_resonance : ``(points,)``, in Hz
    maps : complex ``(channels, points)``, what each channel makes of its ``b1``;
        without them the channels add up

    PyTorch differentiates the result backward by every tensor given.  Single
    precision, or double if ``b1`` is.
    """
    out = _played(b1, dt, None, gradient, positions, off_resonance, maps, None, None)
    return torch.complex(out[0], out[1]), torch.complex(out[2], out[3])


def play_pulse(
    b1,
    dt,
    start=(0.0, 0.0, 1.0),
    *,
    gradient=None,
    positions=None,
    off_resonance=None,
    maps=None,
    T1=None,
    T2=None,
) -> torch.Tensor:
    """The magnetization ``(points, 3)`` after a pulse, from ``start``, one for
    all spins or ``(points, 3)``; at rest it is ``(0, 0, 1)``.

    As ``spinors``, with relaxation if ``T1`` or ``T2`` is given, in ms.
    """
    more = (gradient, positions, off_resonance, maps, T1, T2)
    return _played(b1, dt, start, *more).mT
