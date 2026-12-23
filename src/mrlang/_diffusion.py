"""Diffusion encoding for ``mr.design``: the b-value of a waveform, and the
encoding of the shortest echo time for a b-value.

The design problem is CODE's (Aliotta, Wu, Ennis, Magn Reson Med 77:717,
2017), solved by the solver of :func:`mrlang.design.lobe` (GrOpt's problem,
Loecher, Middione, Ennis, Magn Reson Med 84:3234, 2020).  Both are written
from the papers: GrOpt's code is GPL and was not read, and CODE's program is
not used.  The C++ is ``runtime/design/lobe.h``.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch


class DiffusionEncoding(NamedTuple):
    """What :func:`diffusion_encoding` found."""

    #: The waveform on its axis, in T/m, ``(samples,)``.  Its first sample
    #: starts ``start`` seconds after the centre of the excitation.
    gradient: torch.Tensor
    #: The echo time, in seconds from the centre of the excitation.
    echo_time: float
    #: The b-value of ``gradient``, in s/m^2, as :func:`b_value` reads it.
    b_value: float
    #: When the refocusing pulse starts and ends, in seconds from the centre
    #: of the excitation.  The waveform is zero in between.
    refocus: tuple[float, float]
    #: The time of the first sample's start, as given.
    start: float
    #: The solver's steps, over all the echo times tried.
    steps: int


def b_value(
    g, dt: float, *, inversions: Sequence[float] = (), gamma: float | None = None
):
    """The b-value of a waveform on one axis, in s/m^2.

    ``b = (2 pi gamma)^2 \\int F(t)^2 dt`` with ``F`` the integral of the
    waveform, counted as inverted after every refocusing pulse.  The waveform
    is taken as constant over each sample, so ``F`` is linear over it and
    the integral is exact.  Differentiable.

    1000 s/mm^2 is 1e9 s/m^2.

    Parameters
    ----------
    g : tensor ``(..., samples)``
        The waveform in T/m; time is the last dimension.  For a waveform on
        three axes, the b-value along the direction of each axis is that of
        its column, and their sum is the trace of the b-matrix.
    dt : float
        The raster, in seconds.
    inversions : times in seconds
        The centres of the refocusing pulses, counted from the start of the
        first sample.
    gamma : float
        Gyromagnetic ratio in Hz/T; hydrogen's by default.

    Returns
    -------
    tensor ``(...)``.  It means what it says only for a waveform whose area,
    counted with the inversions, is zero at the echo.
    """
    from .design import GAMMA

    g = torch.as_tensor(g)
    if not g.is_floating_point():
        g = g.to(torch.float64)
    if g.ndim < 1 or g.shape[-1] == 0:
        raise ValueError("a waveform is (..., samples), with at least one sample")
    middle = (
        torch.arange(g.shape[-1], dtype=torch.float64, device=g.device) + 0.5
    ) * dt
    sign = torch.ones_like(middle)
    for at in inversions:
        sign = torch.where(middle > float(at), -sign, sign)
    flow = torch.cumsum(g * sign.to(g.dtype), dim=-1) * dt
    before = torch.cat([torch.zeros_like(flow[..., :1]), flow[..., :-1]], dim=-1)
    squared = (before * before + before * flow + flow * flow).sum(dim=-1) * (dt / 3.0)
    rate = 2.0 * math.pi * (GAMMA if gamma is None else float(gamma))
    return rate * rate * squared


def diffusion_encoding(
    b: float,
    *,
    max_grad: float,
    max_slew: float,
    start: float,
    refocus_duration: float,
    time_to_echo: float,
    nulled: int = 0,
    eddy_nulled: Sequence[float] = (),
    dt: float = 100e-6,
    pns_model=None,
    pns_limit: float = 0.9,
    pns_hold: str = "cuts",
    axis: int | None = None,
    gamma: float | None = None,
    longest: float = 1.0,
    dtype: torch.dtype = torch.float64,
) -> DiffusionEncoding:
    """The diffusion encoding of the shortest echo time for a b-value.

    A spin echo: excitation, a refocusing pulse half way to the echo, and a
    readout that starts ``time_to_echo`` before the echo.  The encoding is one
    waveform of free shape from ``start`` to the readout, zero while the
    refocusing pulse plays, whose moments up to ``nulled`` are zero at its
    end when the part after the pulse is counted as inverted: ``nulled=0`` is
    plain diffusion weighting, 1 is insensitive to constant velocity, 2 to
    constant acceleration too.  Nothing asks the two sides of the pulse to
    be alike, and the shortest encodings are not: where the readout takes
    long before its echo, most of the encoding moves before the pulse.

    This is the problem of CODE (Aliotta, Wu, Ennis, Magn Reson Med 2017):
    for an echo time the waveform of the largest b-value is looked for, and
    the echo time is halved down to the shortest that reaches ``b``.
    The largest b-value is not a convex problem.  The solver of :func:`lobe`
    is pulled along the slope of the b-value at its current waveform (CODE
    maximizes the integral of F, which vanishes once the first moment is
    nulled); an echo time is accepted when an iterate, brought inside every
    limit, reaches the b-value, so what is returned is always within the
    limits, and can be a few raster steps longer than the shortest there is.
    The waveform returned is scaled down to the b-value asked for.

    Parameters
    ----------
    b : float
        The b-value, in s/m^2: 1000 s/mm^2 is ``1e9``.
    max_grad, max_slew : float
        Limits on the amplitude (T/m) and the slew (T/m/s) on the encoding's
        axis.
    start : float
        From the centre of the excitation to where the encoding may begin, in
        seconds: half the excitation, its rephasing, and any navigator.
    refocus_duration : float
        How long the encoding stays silent about the middle of the echo time,
        in seconds: the refocusing pulse with its crushers.
    time_to_echo : float
        From the end of the encoding to the echo, in seconds: the part of the
        readout before the centre of k-space.
    nulled : 0, 1 or 2
        The highest moment that is zero at the end of the encoding.
    eddy_nulled : up to three time constants in seconds
        For each, the eddy currents left at the end of the encoding, where
        the readout starts, are nulled (EN-CODE, Aliotta, Moulin, Ennis,
        Magn Reson Med 2018; read them with :func:`eddy_residual`).  Costs
        echo time.
    dt : float
        The raster of the design.  The cost grows faster than its inverse;
        0.1 ms is CODE's choice.
    pns_model, pns_limit, axis
        As in :func:`lobe`: the nerve response of the encoding, read alone
        and from rest, is held to the limit.
    pns_hold : "cuts" or "slew"
        As in :func:`lobe`.  ``"cuts"`` holds the model itself; ``"slew"``
        lowers the slew where the response is over the limit, ends up to a
        hundredth over it and 1 to 4 % longer, in a tenth of a second where
        the cuts can take seconds.
    gamma : float
        Gyromagnetic ratio in Hz/T; hydrogen's by default.
    longest : float
        The longest encoding tried, in seconds.
    dtype : torch.dtype
        Of the waveform.

    Returns
    -------
    :class:`DiffusionEncoding`.

    The slice selection and the readout have moments of their own, which are
    not counted here, and an encoding that differs on the two sides of the
    refocusing pulse leaves a phase from the concomitant field that a
    symmetric one cancels (CODE corrects it on the scanner).  The nerve
    response is a model's; the scanner's own check decides.
    """
    from .design import GAMMA, _check, _coefficients, _eddies, _hold, _library

    if nulled not in (0, 1, 2):
        raise ValueError("the highest moment nulled is 0, 1 or 2")
    if axis is not None and axis not in (0, 1, 2):
        raise ValueError("the axis is 0, 1 or 2")
    kind, coefficients = (-1, None) if pns_model is None else _coefficients(pns_model)
    rounds, cuts = _hold(pns_hold)
    settings = (ctypes.c_double * 19)(
        float(dt),
        float(max_grad),
        float(max_slew),
        float(b),
        float(start),
        float(refocus_duration),
        float(time_to_echo),
        float(nulled),
        GAMMA if gamma is None else float(gamma),
        -1.0 if axis is None else float(axis),
        float(pns_limit),
        rounds,
        4000.0,
        float(longest),
        *_eddies(eddy_nulled),
        cuts,
    )
    result, samples, steps = ctypes.c_void_p(), ctypes.c_int64(), ctypes.c_int64()
    lib = _library()
    _check(
        lib.mrlang_cpu_design_diffusion(
            settings,
            kind,
            coefficients,
            ctypes.byref(result),
            ctypes.byref(samples),
            ctypes.byref(steps),
        )
    )
    rows = torch.empty(samples.value, 3, dtype=torch.float64)
    lib.mrlang_cpu_design_take(result, rows.data_ptr() if samples.value else None)
    g = rows[:, 0].contiguous()
    echo = float(start) + samples.value * float(dt) + float(time_to_echo)
    read = b_value(g, float(dt), inversions=(0.5 * echo - float(start),), gamma=gamma)
    half = 0.5 * float(refocus_duration)
    return DiffusionEncoding(
        g.to(dtype),
        echo,
        float(read),
        (0.5 * echo - half, 0.5 * echo + half),
        float(start),
        steps.value,
    )
