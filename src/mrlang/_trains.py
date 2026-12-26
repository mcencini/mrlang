"""Refocusing trains whose echoes follow a prescription.

BlochSim's ``blochsim.trains`` (src/blochsim/trains/_prescribed.py and
_busse.py, MIT), copied whole onto tensors: the kernels are runtime/trains.h,
and what is here hands them their buffers, gives the public functions their
units, and solves the Busse prescription around the inversion.  Everything
runs on the host in double precision, as there; angles are in degrees and
times in ms, as for :class:`mrlang.FSE`, which plays the trains.
"""

from __future__ import annotations

__all__ = [
    "centre_echo_for_te",
    "variable_refocusing_flips",
    "effective_te",
    "prescribed_flips",
]

import ctypes
import math

import torch

from ._autograd import Once
from ._runtime import trains_library

F = torch.float64
#: Let the module size its share of the threads against the work.
AUTO_THREADS = 0


class _Call(ctypes.Structure):
    """Mirrors ``Call`` in runtime/cpu/trains.cpp."""

    _fields_ = [
        *((n, ctypes.c_int64) for n in ("count", "echoes", "directions")),
        ("lengths", ctypes.c_void_p),
        *((n, ctypes.c_double) for n in ("e1_first", "e2_first", "e1", "e2")),
        *(
            (n, ctypes.c_void_p)
            for n in "target first_flip maximum d_target d_first_flip flip_in "
            "d_flip_in flip achieved d_flip d_achieved echo d_echo".split()
        ),
        ("threads", ctypes.c_int32),
    ]


FORWARD, INVERSE, FORWARD_TANGENTS, INVERSE_TANGENTS = range(4)


def _launch(what, lengths, shape, relax, threads, **buffers) -> None:
    """One call of the module; the buffers are contiguous and stay alive here."""
    count, echoes, directions = shape
    if count == 0:
        return
    lib = trains_library()
    if lib is None:
        raise NotImplementedError("the refocusing trains have no module built")
    call = _Call()
    call.count, call.echoes, call.directions = count, echoes, directions
    call.lengths = lengths.data_ptr()
    call.e1_first, call.e2_first, call.e1, call.e2 = relax
    call.threads = int(threads)
    for name, value in buffers.items():
        setattr(call, name, None if value is None else value.data_ptr())
    if lib.mrlang_cpu_trains(ctypes.byref(call), what):
        raise ValueError("a train's length is outside its batch's echoes")


def _real(values) -> torch.Tensor:
    """``values`` in double precision; what is not a tensor is read as that."""
    if isinstance(values, torch.Tensor):
        return values.detach().to("cpu", F)
    return torch.as_tensor(values, dtype=F)


def _block(values, dtype=F) -> torch.Tensor:
    return values.to(dtype).contiguous()


def _wants_gradient(*values) -> bool:
    return torch.is_grad_enabled() and any(
        isinstance(value, torch.Tensor) and value.requires_grad for value in values
    )


class _Linked(Once):
    """What the kernels computed, tied to the tensors it was computed from.

    ``compute`` returns the results and the way back: a function of the
    gradients by the results that returns those by the inputs, which it forms
    from the kernels' tangents along every input.  A train has few echoes, so
    the whole matrix of derivatives is small.
    """

    @staticmethod
    def forward(ctx, compute, *inputs):
        results, ctx.pull = compute(*inputs)
        ctx.like = [(value.dtype, value.device) for value in inputs]
        return results

    @staticmethod
    def backward(ctx, *by_results):
        by_inputs = ctx.pull(*by_results)
        moved = [
            None if value is None else value.to(device, dtype)
            for value, (dtype, device) in zip(by_inputs, ctx.like, strict=True)
        ]
        return (None, *moved)


def _one_per_echo(shape: tuple[int, ...], echoes: int, more: int = 0) -> torch.Tensor:
    """Directions ``(echoes + more, *shape, echoes)``: one along each echo of
    every train, and ``more`` along none."""
    eye = torch.eye(echoes + more, echoes, dtype=F)
    return eye.reshape(echoes + more, *(1,) * len(shape), echoes).expand(
        echoes + more, *shape, echoes
    )


def relaxation(ESP, first_ESP, T1, T2) -> tuple[float, float, float, float]:
    """Relaxation over half an echo interval: ``(e1_first, e2_first, e1, e2)``.

    The first pair is the interval from the excitation to the first echo, the
    second every later one. Times are in ms; an infinite relaxation time is no
    relaxation, and without any the spacing is not needed.
    """
    times = [float(T1), float(T2)]
    if any(math.isnan(t) or t <= 0 for t in times):
        raise ValueError("T1 and T2 must be positive")
    if ESP is None:
        if all(math.isinf(t) for t in times) and first_ESP is None:
            return 1.0, 1.0, 1.0, 1.0
        raise ValueError("relaxation and first_ESP need the echo spacing ESP")
    first = ESP if first_ESP is None else first_ESP
    spacing = [float(first), float(ESP)]
    if any(not math.isfinite(s) or s <= 0 for s in spacing):
        raise ValueError("ESP and first_ESP must be positive and finite")
    e1_first, e1 = (math.exp(-s / 2 / times[0]) for s in spacing)
    e2_first, e2 = (math.exp(-s / 2 / times[1]) for s in spacing)
    return e1_first, e2_first, e1, e2


def _rows(values, name: str) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``values`` as contiguous float64 ``(trains, echoes)``, and its batch shape."""
    array = _real(values)
    if array.ndim < 1 or array.shape[-1] < 1:
        raise ValueError(f"{name} needs its echoes on the last axis")
    rows = array.reshape(-1, array.shape[-1]).contiguous()
    return rows, tuple(array.shape[:-1])


def _lengths(lengths, shape: tuple[int, ...], echoes: int) -> torch.Tensor:
    """The echoes each train of a batch of ``shape`` plays, one per train."""
    if lengths is None:
        return torch.full((math.prod(shape),), echoes, dtype=torch.int64)
    played = torch.as_tensor(lengths).detach().to("cpu", torch.int64)
    played = played.broadcast_to(shape).reshape(-1).contiguous()
    if bool((played < 1).any()) or bool((played > echoes).any()):
        raise ValueError("lengths must lie in [1, echoes]")
    return played


def inverse_rows(
    target, lengths, first_rad, relax, threads=AUTO_THREADS, maximum_rad=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flip angles (rad) and achieved echoes of ``(trains, echoes)`` targets.

    ``maximum_rad``, one per train, bounds every solved angle; none is pi.
    """
    target, lengths = _block(target), _block(lengths, torch.int64)
    count, echoes = target.shape
    flip, achieved = torch.empty_like(target), torch.empty_like(target)
    _launch(
        INVERSE,
        lengths,
        (count, echoes, 0),
        relax,
        threads,
        target=target,
        first_flip=None if first_rad is None else _block(first_rad),
        maximum=None if maximum_rad is None else _block(maximum_rad),
        flip=flip,
        achieved=achieved,
    )
    return flip, achieved


def inverse_rows_tangents(
    target,
    d_target,
    lengths,
    first_rad,
    d_first_rad,
    relax,
    threads=AUTO_THREADS,
    maximum_rad=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """What :func:`inverse_rows` returns, and its derivatives along directions.

    ``d_target`` is ``(trains, directions, echoes)`` and ``d_first_rad``
    ``(trains, directions)``; the derivatives of the flip angles (rad) and of
    the achieved echoes come back shaped like ``d_target``.
    """
    target, d_target = _block(target), _block(d_target)
    lengths = _block(lengths, torch.int64)
    count, echoes = target.shape
    directions = d_target.shape[1]
    if d_target.shape != (count, directions, echoes) or directions < 1:
        raise ValueError("target tangents must be (trains, directions, echoes)")
    flip, achieved = torch.empty_like(target), torch.empty_like(target)
    d_flip, d_achieved = torch.empty_like(d_target), torch.empty_like(d_target)
    if d_first_rad is not None:
        d_first_rad = _block(d_first_rad)
        if d_first_rad.shape != (count, directions):
            raise ValueError("first-angle tangents must be (trains, directions)")
    _launch(
        INVERSE_TANGENTS,
        lengths,
        (count, echoes, directions),
        relax,
        threads,
        target=target,
        first_flip=None if first_rad is None else _block(first_rad),
        maximum=None if maximum_rad is None else _block(maximum_rad),
        d_target=d_target,
        d_first_flip=d_first_rad,
        flip=flip,
        achieved=achieved,
        d_flip=d_flip,
        d_achieved=d_achieved,
    )
    return flip, achieved, d_flip, d_achieved


def forward_rows_tangents(
    flip_rad, d_flip_rad, lengths, relax, threads=AUTO_THREADS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Echoes of ``(trains, echoes)`` flip angles, and their derivatives.

    ``d_flip_rad`` is ``(trains, directions, echoes)``, in radians; the
    derivatives of the echoes come back in the same shape.
    """
    flip_rad, d_flip_rad = _block(flip_rad), _block(d_flip_rad)
    lengths = _block(lengths, torch.int64)
    count, echoes = flip_rad.shape
    directions = d_flip_rad.shape[1]
    if d_flip_rad.shape != (count, directions, echoes) or directions < 1:
        raise ValueError("flip tangents must be (trains, directions, echoes)")
    echo, d_echo = torch.empty_like(flip_rad), torch.empty_like(d_flip_rad)
    _launch(
        FORWARD_TANGENTS,
        lengths,
        (count, echoes, directions),
        relax,
        threads,
        flip_in=flip_rad,
        d_flip_in=d_flip_rad,
        echo=echo,
        d_echo=d_echo,
    )
    return echo, d_echo


def forward_rows(flip_rad, lengths, relax, threads=AUTO_THREADS) -> torch.Tensor:
    """Echoes of ``(trains, echoes)`` flip angles, in radians."""
    flip_rad, lengths = _block(flip_rad), _block(lengths, torch.int64)
    count, echoes = flip_rad.shape
    echo = torch.empty_like(flip_rad)
    _launch(
        FORWARD,
        lengths,
        (count, echoes, 0),
        relax,
        threads,
        flip_in=flip_rad,
        echo=echo,
    )
    return echo


def equivalent_te(flip_rad, lengths, relax, T2, threads=AUTO_THREADS) -> torch.Tensor:
    """Contrast-equivalent echo times (ms) of ``(trains, echoes)`` flip angles."""
    relaxed = forward_rows(flip_rad, lengths, relax, threads).abs()
    free = forward_rows(flip_rad, lengths, (1.0, 1.0, 1.0, 1.0), threads).abs()
    equivalent = -T2 * torch.log(relaxed / free)
    return torch.where(free > 1e-12, equivalent, math.nan)


def prescribed_flips(
    signal,
    *,
    first_flip=None,
    ESP: float | None = None,
    first_ESP: float | None = None,
    T1: float = math.inf,
    T2: float = math.inf,
    lengths=None,
    threads: int = AUTO_THREADS,
    signal_tangents=None,
    first_flip_tangents=None,
    maximum_flip=None,
) -> tuple[torch.Tensor, ...]:
    """Design a CPMG refocusing train from target echo amplitudes.

    Assume an ideal 90-degree excitation in quadrature to the refocusing pulses,
    each centred between adjacent echo times. Invert the EPG recurrence for
    each echo in sequence: the state before its refocusing pulse determines
    the echo amplitude as a function of that pulse's flip angle. The solver
    selects the smallest angle between zero and the prescribed maximum that
    reproduces the target amplitude. If the target is unreachable, choose the
    angle giving the nearest achievable amplitude. The returned achieved echo
    amplitudes therefore indicate how closely the train meets the prescription.

    ``signal`` is ``(..., echoes)``, as fractions of the excited magnetization.
    ``first_flip`` (degrees, one per train) fixes the first pulse, and the
    first amplitude is then ignored. ``ESP`` and ``first_ESP`` (ms; the time
    from the excitation to the first echo, ``ESP`` by default) are needed only
    with relaxation, ``T1`` and ``T2`` in ms. ``lengths`` gives each train of
    a batch its own echo count; entries past it are zero. ``maximum_flip``
    (degrees in (0, 180], one per train) bounds every solved angle, not
    ``first_flip``. ``threads`` is the number of threads, 0 for one per 64
    trains.

    Returns the flip angles in degrees and the achieved amplitudes, both
    shaped like ``signal``. With ``signal_tangents``, ``(directions, ...,
    echoes)``, and optionally ``first_flip_tangents``, ``(directions, ...)`` in
    degrees, also the derivatives of both along each direction, shaped like
    ``signal_tangents``. They differentiate the closed-form angle and carry
    the derivative states through the train; for a target out of reach the
    angle answers to the states before it, not to the target.

    Recovered longitudinal magnetization refocuses at the pulses, not at the
    echoes, and does not contribute in this model; T1 acts through the
    relaxation of the longitudinal states.

    A ``signal`` or ``first_flip`` that requires a gradient gets one through
    both results, formed from the same derivatives.

    >>> import torch
    >>> flip, achieved = prescribed_flips(torch.ones(8))
    >>> bool(torch.allclose(flip, torch.full((8,), 180.0, dtype=torch.float64)))
    True
    """
    if _wants_gradient(signal, first_flip):
        if signal_tangents is not None:
            raise ValueError("ask for tangents or for a gradient, not for both")
        return _prescribed_with_gradient(
            signal,
            first_flip,
            dict(
                ESP=ESP,
                first_ESP=first_ESP,
                T1=T1,
                T2=T2,
                lengths=lengths,
                threads=threads,
                maximum_flip=maximum_flip,
            ),
        )
    target, shape = _rows(signal, "signal")
    count, echoes = target.shape
    if not bool(torch.isfinite(target).all()):
        raise ValueError("signal must be finite")
    relax = relaxation(ESP, first_ESP, T1, T2)
    first = None
    if first_flip is not None:
        first = torch.deg2rad(_real(first_flip).broadcast_to(shape).reshape(count))
        if not bool(torch.isfinite(first).all()):
            raise ValueError("first_flip must be finite")
    played = _lengths(lengths, shape, echoes)
    maximum = None
    if maximum_flip is not None:
        maximum = torch.deg2rad(_real(maximum_flip).broadcast_to(shape).reshape(count))
        if not bool(((maximum > 0) & (maximum <= math.pi)).all()):
            raise ValueError("maximum_flip must lie in (0, 180] degrees")
    if signal_tangents is None:
        if first_flip_tangents is not None:
            raise ValueError("first_flip_tangents needs signal_tangents")
        flip, achieved = inverse_rows(target, played, first, relax, threads, maximum)
        return (
            torch.rad2deg(flip).reshape(*shape, echoes),
            achieved.reshape(*shape, echoes),
        )
    tangents = _real(signal_tangents)
    if tangents.ndim < 2 or tuple(tangents.shape[1:]) != (*shape, echoes):
        raise ValueError("signal_tangents must be shaped (directions, *signal.shape)")
    directions = tangents.shape[0]
    d_target = tangents.reshape(directions, count, echoes).movedim(0, 1)
    d_first = None
    if first_flip_tangents is not None:
        if first is None:
            raise ValueError("first_flip_tangents needs first_flip")
        d_first = torch.deg2rad(
            _real(first_flip_tangents)
            .broadcast_to((directions, *shape))
            .reshape(directions, count)
            .T
        )
    if not bool(torch.isfinite(d_target).all()) or (
        d_first is not None and not bool(torch.isfinite(d_first).all())
    ):
        raise ValueError("tangents must be finite")
    flip, achieved, d_flip, d_achieved = inverse_rows_tangents(
        target, d_target, played, first, d_first, relax, threads, maximum
    )

    def back(values: torch.Tensor) -> torch.Tensor:
        return values.movedim(1, 0).reshape(directions, *shape, echoes)

    return (
        torch.rad2deg(flip).reshape(*shape, echoes),
        achieved.reshape(*shape, echoes),
        torch.rad2deg(back(d_flip)),
        back(d_achieved),
    )


def _prescribed_with_gradient(signal, first_flip, settings) -> tuple:
    """:func:`prescribed_flips` for tensors that require a gradient, by the
    echoes asked for and by the first angle."""
    signal = torch.as_tensor(signal)
    if signal.ndim < 1 or signal.shape[-1] < 1:
        raise ValueError("signal needs its echoes on the last axis")
    shape, echoes = tuple(signal.shape[:-1]), signal.shape[-1]
    given = first_flip is not None
    inputs = [signal]
    if given:
        inputs.append(torch.as_tensor(first_flip).broadcast_to(shape))

    def compute(target, *first):
        tangents = {"signal_tangents": _one_per_echo(shape, echoes, int(given))}
        if given:
            along = torch.zeros((echoes + 1, *shape), dtype=F)
            along[echoes] = 1.0
            tangents.update(first_flip=first[0], first_flip_tangents=along)
        flip, achieved, d_flip, d_achieved = prescribed_flips(
            target.detach(), **settings, **tangents
        )

        def pull(by_flip, by_achieved):
            total = torch.einsum("d...e,...e->d...", d_flip, by_flip.to("cpu", F))
            total = total + torch.einsum(
                "d...e,...e->d...", d_achieved, by_achieved.to("cpu", F)
            )
            by_target = total[:echoes].movedim(0, -1)
            return (by_target, total[echoes]) if given else (by_target,)

        return (flip, achieved), pull

    return _Linked.apply(compute, *inputs)


def effective_te(
    flip,
    ESP: float,
    *,
    first_ESP: float | None = None,
    T1: float = 1000.0,
    T2: float = 100.0,
    threads: int = AUTO_THREADS,
    flip_tangents=None,
):
    """Compute the contrast-equivalent echo time of a variable-angle refocusing train.

    Reduced refocusing angles create stimulated-echo pathways that store some
    magnetization longitudinally and thus alter the transverse decay compared
    with an ideal 180-degree train. For each echo, define the equivalent
    monoexponential T2 decay time as ``-T2 * log(S / S0)``, where S is the echo
    amplitude with reference-tissue relaxation and S0 the amplitude of the same
    echo without relaxation.

    ``flip`` is ``(..., echoes)`` in degrees, each in [0, 180]; ``ESP`` and
    ``first_ESP`` (the time from the excitation to the first echo, ``ESP`` by
    default) in ms; ``T1`` and ``T2`` the reference tissue's, in ms.

    Returns the equivalent echo times in ms, shaped like ``flip``; an echo
    with no signal has none (``nan``). With ``flip_tangents``, ``(directions,
    ..., echoes)`` in degrees, also their exact derivatives along each
    direction, in ms per degree.

    The signal model is that of :func:`prescribed_flips`: an ideal 90-degree
    excitation of fully relaxed magnetization and instantaneous CPMG
    refocusing, without slice-profile, off-resonance or transmit variation.
    The value depends on the reference tissue; at 180 degrees it is the echo
    time itself.

    A ``flip`` that requires a gradient gets one, formed from the same
    derivatives.

    >>> import torch
    >>> te = effective_te([180.0] * 3, 4.0)
    >>> bool(torch.allclose(te, torch.tensor([4.0, 8.0, 12.0], dtype=torch.float64)))
    True
    """
    if _wants_gradient(flip):
        if flip_tangents is not None:
            raise ValueError("ask for tangents or for a gradient, not for both")
        settings = dict(first_ESP=first_ESP, T1=T1, T2=T2, threads=threads)

        def compute(angles):
            along = _one_per_echo(tuple(angles.shape[:-1]), angles.shape[-1])
            times, slopes = effective_te(
                angles.detach(), ESP, flip_tangents=along, **settings
            )
            # An echo without signal has no echo time, and moves no angle.
            slopes = torch.nan_to_num(slopes, nan=0.0)
            return times, lambda by_times: (
                torch.einsum("d...e,...e->...d", slopes, by_times.to("cpu", F)),
            )

        return _Linked.apply(compute, torch.as_tensor(flip))
    angles, shape = _rows(flip, "flip")
    if not bool(torch.isfinite(angles).all()) or bool(
        ((angles < 0) | (angles > 180 + 1e-6)).any()
    ):
        raise ValueError("flip must be finite degrees in [0, 180]")
    if not (math.isfinite(T1) and math.isfinite(T2)):
        raise ValueError("the reference T1 and T2 must be finite")
    relax = relaxation(ESP, first_ESP, T1, T2)
    echoes = angles.shape[-1]
    lengths = _lengths(None, shape, echoes)
    if flip_tangents is None:
        equivalent = equivalent_te(torch.deg2rad(angles), lengths, relax, T2, threads)
        return equivalent.reshape(*shape, echoes)
    tangents = _real(flip_tangents)
    if tangents.ndim < 2 or tuple(tangents.shape[1:]) != (*shape, echoes):
        raise ValueError("flip_tangents must be shaped (directions, *flip.shape)")
    if not bool(torch.isfinite(tangents).all()):
        raise ValueError("flip_tangents must be finite")
    directions = tangents.shape[0]
    d_flip = torch.deg2rad(tangents.reshape(directions, -1, echoes).movedim(0, 1))
    rad = torch.deg2rad(angles)
    relaxed, d_relaxed = forward_rows_tangents(rad, d_flip, lengths, relax, threads)
    free, d_free = forward_rows_tangents(
        rad, d_flip, lengths, (1.0, 1.0, 1.0, 1.0), threads
    )
    equivalent = -T2 * torch.log(relaxed.abs() / free.abs())
    slope = -T2 * (d_relaxed / relaxed[:, None] - d_free / free[:, None])
    valid = free.abs() > 1e-12
    equivalent = torch.where(valid, equivalent, math.nan)
    slope = torch.where(valid[:, None], slope, math.nan)
    return (
        equivalent.reshape(*shape, echoes),
        slope.movedim(1, 0).reshape(directions, *shape, echoes),
    )


# Busse trains: a prescribed pseudo-steady-state signal, inverted
# (src/blochsim/trains/_busse.py).

#: No relaxation: the prescription is of coherence, not of a tissue's signal.
_FREE = (1.0, 1.0, 1.0, 1.0)
#: Echoes the opening transient is given before the ramp to the centre starts.
_RAMP_START = 5
#: Newton steps a train is given, the halvings a step is, the steps a
#: bracket is closed in, and the residual a train stops at, in degrees.
_NEWTON_STEPS = 40
_HALVINGS = 8
_BRACKET_STEPS = 80
_CONVERGED_DEG = 1e-10
#: What a solved train is held to: its three angles, in degrees, and the
#: echoes it gives against the ones prescribed.
_ANGLE_TOLERANCE_DEG = 1e-6
_SIGNAL_TOLERANCE = 1e-10
#: Degrees of residual a unit of echo out of reach counts for.
_SHORTFALL_DEG = 360.0


def _pss(flip_deg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pseudo-steady-state echo amplitude of a constant train of one flip angle.

    ``sqrt(s) * P(s * (1 + sin(alpha)**2 / (8 * s**4)))`` with ``s`` the sine of
    half the angle and ``P`` the Legendre function of degree -1/2, which is
    the reciprocal of an arithmetic-geometric mean. Returns the amplitude and
    its derivative with respect to the angle, per degree, carried through the
    same iteration.
    """
    angle = torch.deg2rad(flip_deg)
    sine = torch.sin(angle / 2)
    d_sine = 0.5 * torch.cos(angle / 2)
    excess = torch.sin(angle) ** 2 / (8 * sine**4)
    d_excess = (
        2 * torch.sin(angle) * torch.cos(angle) / (8 * sine**4)
        - 4 * excess * d_sine / sine
    )
    argument = sine * (1 + excess)
    d_argument = d_sine * (1 + excess) + sine * d_excess
    arithmetic = torch.ones_like(argument)
    d_arithmetic = torch.zeros_like(argument)
    geometric = torch.sqrt((1 + argument) / 2)
    d_geometric = d_argument / (4 * geometric)
    for _ in range(10):
        mean = torch.sqrt(arithmetic * geometric)
        d_mean = (d_arithmetic * geometric + arithmetic * d_geometric) / (2 * mean)
        arithmetic, d_arithmetic = (
            (arithmetic + geometric) / 2,
            (d_arithmetic + d_geometric) / 2,
        )
        geometric, d_geometric = mean, d_mean
    root = torch.sqrt(sine)
    value = root / arithmetic
    slope = (d_sine / (2 * root) - value * d_arithmetic) / arithmetic
    return value, math.radians(1.0) * slope


def _target(
    controls: torch.Tensor,
    lengths: torch.Tensor,
    centres: torch.Tensor,
    max_flip: torch.Tensor,
    decay: torch.Tensor,
    echoes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The prescribed echoes of ``(trains, 3)`` pseudo-steady-state controls.

    The controls are flip angles whose pseudo-steady-state amplitudes the
    signal passes through: the first at the end of the opening transient, the
    second at the centre echo, the third at the last echo. Returns the echoes,
    ``(trains, echoes)``, and their derivatives, ``(trains, 4, echoes)``, per
    degree of each control and of ``max_flip``.
    """
    levels, slopes = _pss(controls.T)
    low, middle, final = levels[:, :, None]
    echo = torch.arange(echoes, dtype=F)[None, :]
    centre = centres[:, None].to(F)
    ramp = ((echo - _RAMP_START) / (centre - _RAMP_START)).clamp(0, 1) ** 1.5
    rise = (echo - centre) / (lengths[:, None] - 1 - centre)
    past = echo > centre
    signal = torch.where(
        past, middle + (final - middle) * rise, low + (middle - low) * ramp
    )
    half = torch.deg2rad(max_flip[:, None] / 2)
    first = torch.sin(half) ** 2
    transient = torch.exp(-echo / decay[:, None])
    target = signal + (first - low) * transient
    derivatives = torch.stack(
        (
            slopes[0][:, None] * (torch.where(past, 0.0, 1 - ramp) - transient),
            slopes[1][:, None] * torch.where(past, 1 - rise, ramp),
            slopes[2][:, None] * torch.where(past, rise, 0.0),
            math.radians(0.5) * torch.sin(2 * half) * transient,
        ),
        dim=1,
    )
    return target, derivatives


class _Trains:
    """A batch of trains to solve: what each is asked for, and how to try it.

    The inversion is causal: the angles up to an echo answer to the echoes
    prescribed up to it and to nothing after. So the first two controls, which
    shape the prescription up to the centre echo, are solved against the
    lowest angle before the centre and the angle at it, on the trains cut at
    their centres; the third, which only sets the rise past the centre, is
    then solved against the last angle alone.
    """

    def __init__(self, lengths, centres, wanted, decay, threads: int) -> None:
        self.lengths = lengths
        self.centres = centres
        self.wanted = wanted
        self.decay = decay
        self.threads = threads

    def evaluate(self, controls, rows, opening: bool = False):
        """Try ``controls`` on the trains ``rows``, which may repeat.

        Returns the three angles each trial plays less the ones it is asked
        for, with what its echoes fall short by added in; its flip angles in
        degrees; its echoes; and the echoes prescribed. With ``opening`` the
        trains are cut after their centre echoes, which is all the first two
        controls reach, and the third residual is not formed.

        An echo out of reach gets the nearest angle whatever the controls
        are, so the angles alone stop answering to them. What the echoes
        fall short by does not, and it is added where the level it answers
        to is: before the centre, at it, and past it. A train that meets its
        prescription falls short of nothing, so the roots are the same.
        """
        return self._trial(controls, rows, opening, None)[:4]

    def slopes(self, controls, rows, directions, opening: bool = False):
        """What :meth:`evaluate` returns first, with derivatives along ``directions``.

        ``directions`` is ``(k, 4)``: each row a change of the three controls
        and of the maximum angle, in degrees. Returns the residuals
        ``(trains, 3)``, their derivatives ``(trains, 3, k)``, the flip angles
        ``(trains, echoes)`` and their derivatives ``(trains, k, echoes)``,
        all in degrees. The derivative of the residuals leaves out the angles
        asked for, which they are taken less.
        """
        residual, flip, _, _, d_residual, d_flip = self._trial(
            controls, rows, opening, directions
        )
        return residual, d_residual, flip, d_flip

    def _trial(self, controls, rows, opening: bool, directions) -> tuple:
        centres = self.centres[rows]
        lengths = centres + 1 if opening else self.lengths[rows]
        wanted = self.wanted[rows]
        echoes = int(lengths.max())
        target, d_target = _target(
            controls,
            self.lengths[rows],
            centres,
            wanted[:, 2],
            self.decay[rows],
            echoes,
        )
        first = torch.deg2rad(wanted[:, 2])
        if directions is None:
            flip, achieved = inverse_rows(target, lengths, first, _FREE, self.threads)
        else:
            d_target = torch.einsum("kj,tje->tke", directions, d_target)
            d_first = torch.deg2rad(directions[:, 3]).expand(len(rows), len(directions))
            flip, achieved, d_flip, d_achieved = inverse_rows_tangents(
                target, d_target, lengths, first, d_first, _FREE, self.threads
            )
            d_flip = torch.rad2deg(d_flip)
        flip = torch.rad2deg(flip)
        echo = torch.arange(echoes)[None, :]
        centre = centres[:, None]
        each = torch.arange(len(rows))
        played = echo < lengths[:, None]
        short = _SHORTFALL_DEG * torch.where(played, target - achieved, 0.0)
        opened = torch.where((echo >= 1) & (echo < centre), flip, math.inf)
        lowest = opened.argmin(dim=1)
        residual = torch.stack(
            (
                opened[each, lowest] + torch.where(echo < centre, short, 0.0).sum(1),
                flip[each, centres] + short[each, centres],
                flip[each, lengths - 1] + torch.where(echo > centre, short, 0.0).sum(1),
            ),
            dim=1,
        )
        if directions is None:
            return residual - wanted, flip, achieved, target
        d_short = _SHORTFALL_DEG * torch.where(
            played[:, None, :], d_target - d_achieved, 0.0
        )
        before, after = (echo < centre)[:, None, :], (echo > centre)[:, None, :]
        d_residual = torch.stack(
            (
                d_flip[each, :, lowest] + torch.where(before, d_short, 0.0).sum(2),
                d_flip[each, :, centres] + d_short[each, :, centres],
                d_flip[each, :, lengths - 1] + torch.where(after, d_short, 0.0).sum(2),
            ),
            dim=1,
        )
        return residual - wanted, flip, achieved, target, d_residual, d_flip

    def accepted(self, controls, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """Whether each trial is a train that meets its prescription, and its flips."""
        residual, flip, achieved, target = self.evaluate(controls, rows)
        wanted = self.wanted[rows]
        played = torch.arange(flip.shape[1])[None, :] < self.lengths[rows, None]
        low = wanted[:, :1] - _ANGLE_TOLERANCE_DEG
        high = wanted[:, 2:] + _ANGLE_TOLERANCE_DEG
        valid = (
            torch.isfinite(torch.where(played, flip, 0.0)).all(1)
            & (residual.abs().amax(1) < _ANGLE_TOLERANCE_DEG)
            & (
                torch.where(played, (achieved - target).abs(), 0.0) < _SIGNAL_TOLERANCE
            ).all(1)
            & torch.where(played, flip >= low, True).all(1)
            & torch.where(played, flip <= high, True).all(1)
            & (controls[:, 0] > 0)
            & (torch.diff(controls, dim=1) > 0).all(1)
            & (controls[:, 2] < 180)
        )
        return valid, torch.where(played, flip, 0.0)

    def _opening(self, controls, rows) -> torch.Tensor:
        """The two residuals the first two controls answer to."""
        return self.evaluate(controls, rows, opening=True)[0][:, :2]

    def newton(self, controls, rows) -> torch.Tensor:
        """The first two controls of ``rows`` by damped Newton steps, in place.

        The Jacobian is carried through the inversion with the residual, and
        a step is halved until it brings the residual down: the residual has
        kinks, where the lowest angle moves to another echo or an echo comes
        within reach. A train stops at its own residual and takes no further
        part, so what it converges to does not depend on the batch it was
        solved in. Returns which trains converged.
        """
        active = torch.arange(len(rows))
        converged = torch.zeros(len(rows), dtype=torch.bool)
        for _ in range(_NEWTON_STEPS):
            if not active.numel():
                break
            base, jacobian = self._opening_slopes(controls[active], rows[active])
            done = base.abs().amax(1) < _CONVERGED_DEG
            converged[active[done]] = True
            active, base, jacobian = active[~done], base[~done], jacobian[~done]
            determinant = torch.linalg.det(jacobian)
            solvable = (
                torch.isfinite(determinant)
                & (determinant.abs() > 1e-300)
                & torch.isfinite(base).all(1)
            )
            active, base = active[solvable], base[solvable]
            if not active.numel():
                break
            correction = torch.linalg.solve(jacobian[solvable], base[..., None])
            correction = correction[..., 0].clamp(-10, 10)
            size = torch.linalg.vector_norm(base, dim=1)
            pending = torch.arange(active.numel())
            taken = torch.zeros(active.numel(), dtype=torch.bool)
            for halving in range(_HALVINGS + 1):
                if not pending.numel():
                    break
                trial = controls[active[pending]].clone()
                trial[:, :2] -= correction[pending] / 2**halving
                tried = self._opening(trial, rows[active[pending]])
                better = torch.linalg.vector_norm(tried, dim=1) < size[pending]
                controls[active[pending[better]]] = trial[better]
                taken[pending[better]] = True
                pending = pending[~better]
            # A train no step improves has stalled, and is left where it is.
            active = active[taken]
        return converged

    def _opening_slopes(self, controls, rows) -> tuple[torch.Tensor, torch.Tensor]:
        """The two residuals of :meth:`_opening`, and their 2 x 2 Jacobian."""
        residual, d_residual, _, _ = self.slopes(
            controls, rows, torch.eye(4, dtype=F)[:2], opening=True
        )
        return residual[:, :2], d_residual[:, :2, :]

    def hybrid(self, row: int) -> torch.Tensor:
        """The first two controls of one train from Powell's hybrid method.

        It follows a root across kinks a damped Newton step can stall at.
        """
        from ._hybrid import hybrid_root

        rows = torch.tensor([row])
        trial = self.wanted[row : row + 1].clone()

        def residual(controls: list[float]) -> tuple[list, list]:
            trial[0, :2] = torch.tensor(controls, dtype=F)
            value, jacobian = self._opening_slopes(trial, rows)
            return value[0].tolist(), jacobian[0].tolist()

        root = hybrid_root(residual, self.wanted[row, :2].tolist(), tol=1e-9)
        trial[0, :2] = torch.tensor(root, dtype=F)
        return trial

    def closing(self, controls, rows) -> None:
        """The third control of ``rows``, in place, bracketed and closed in on.

        Between the second control, where the prescription is flat past the
        centre, and 180 degrees, where it rises to the whole echo, the last
        angle crosses the one asked for. The bracket is closed by false
        position with the Illinois correction, which cannot leave it.
        """

        def last(third, which) -> torch.Tensor:
            trial = controls[which].clone()
            trial[:, 2] = third
            return self.evaluate(trial, rows[which])[0][:, 2]

        every = torch.arange(len(rows))
        low = controls[:, 1].clone()
        high = torch.full((len(rows),), 180.0 - 1e-9, dtype=F)
        at_low, at_high = last(low, every), last(high, every)
        # Which end the last step left in place: -1 the low one, 1 the high.
        kept = torch.zeros(len(rows), dtype=torch.int8)
        active = torch.nonzero((at_low < 0) & (at_high > 0)).reshape(-1)
        controls[:, 2] = math.nan
        for _ in range(_BRACKET_STEPS):
            if not active.numel():
                break
            a, b = low[active], high[active]
            fa, fb = at_low[active], at_high[active]
            third = b - fb * (b - a) / (fb - fa)
            value = last(third, active)
            controls[active, 2] = third
            below = value < 0
            side = torch.where(below, 1, -1).to(torch.int8)
            # An end left in place twice running has its value halved, or
            # it would hold the bracket open while the other end crept up.
            again = kept[active] == side
            at_high[active] = torch.where(below, torch.where(again, fb / 2, fb), value)
            at_low[active] = torch.where(below, value, torch.where(again, fa / 2, fa))
            high[active] = torch.where(below, b, third)
            low[active] = torch.where(below, third, a)
            kept[active] = side
            active = active[
                torch.isfinite(value)
                & (value.abs() >= _CONVERGED_DEG)
                & (high[active] - low[active] > 1e-13)
            ]

    def solve(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Flip angles in degrees, zero past each train, and which trains exist."""
        rows = torch.arange(len(self.lengths))
        controls = self.wanted.clone()
        converged = self.newton(controls, rows)
        for row in torch.nonzero(~converged).reshape(-1).tolist():
            one = rows[row : row + 1]
            trial = self.hybrid(row)
            if bool(self.newton(trial, one)[0]):
                controls[one] = trial
        self.closing(controls, rows)
        self.controls = controls
        return self.accepted(controls, rows)[::-1]

    def jacobian(self) -> torch.Tensor:
        """Derivatives of the solved flip angles with respect to the three asked for.

        The controls solve ``g(c, w) = w``, with ``g`` the three angles the
        train plays; the maximum angle ``w[2]`` also enters ``g`` directly, as
        the first pulse and through the opening transient. By the implicit
        function theorem the controls move by ``G_c^-1 (I - G_w)`` and the
        angles by ``F_c`` of that plus ``F_w``. Returns ``(trains, echoes,
        3)``, in degrees per degree of the minimum, centre and maximum angle.
        """
        rows = torch.arange(len(self.lengths))
        _, d_residual, _, d_flip = self.slopes(
            self.controls, rows, torch.eye(4, dtype=F)
        )
        moved = torch.eye(3, dtype=F).expand(len(rows), 3, 3).clone()
        moved[:, :, 2] -= d_residual[:, :, 3]
        controls = torch.linalg.solve(d_residual[:, :, :3], moved)
        slopes = torch.einsum("tke,tkw->tew", d_flip[:, :3], controls)
        slopes[..., 2] += d_flip[:, 3]
        played = torch.arange(d_flip.shape[2])[None, :] < self.lengths[:, None]
        return torch.where(played[..., None], slopes, 0.0)


def _integers(values, name: str) -> torch.Tensor:
    """``values`` as integers, refusing what only rounds to one."""
    try:
        array = torch.as_tensor(values)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError(f"{name} must be an integer") from None
    if array.dtype == torch.bool or array.is_floating_point() or array.is_complex():
        raise ValueError(f"{name} must be an integer")
    return array.detach().to("cpu", torch.int64)


def _prescription(length, min_flip, centre_flip, max_flip, initial_decay):
    """The batch shape, and each train's length, three angles and decay."""
    arrays = torch.broadcast_tensors(
        _integers(length, "length"),
        _real(min_flip),
        _real(centre_flip),
        _real(max_flip),
        _real(initial_decay),
    )
    shape = tuple(arrays[0].shape)
    lengths = arrays[0].reshape(-1)
    wanted = torch.stack([array.reshape(-1) for array in arrays[1:4]], dim=1)
    decay = arrays[4].reshape(-1)
    if bool((lengths < 1).any()):
        raise ValueError("length must be positive")
    ordered = (
        torch.isfinite(wanted).all(1)
        & (wanted[:, 0] > 0)
        & (wanted[:, 0] < wanted[:, 1])
        & (wanted[:, 1] < wanted[:, 2])
        & (wanted[:, 2] < 180)
    )
    if not bool(ordered.all()):
        raise ValueError(
            "flip angles must satisfy 0 < min_flip < centre_flip < max_flip < 180"
        )
    if not bool(torch.isfinite(decay).all()) or bool((decay <= 0).any()):
        raise ValueError("initial_decay must be positive and finite")
    return shape, lengths, wanted, decay


def variable_refocusing_flips(
    length,
    *,
    min_flip=25.0,
    centre_flip=70.0,
    max_flip=120.0,
    centre_echo=None,
    startup_echoes=6,
    initial_decay=1.3,
    threads: int = AUTO_THREADS,
    jacobian: bool = False,
):
    """Design a long variable-flip-angle FSE refocusing train using the Busse method.

    Prescribe a relaxation-free echo amplitude envelope: an initial transient,
    an increase toward the central echo, and a linear increase toward the final
    echo. Each prescribed level corresponds to the pseudo-steady-state echo
    amplitude of a specified flip angle [1]_ [2]_. Compute the refocusing
    angles by EPG inversion (:func:`prescribed_flips`), and iteratively adjust
    the envelope levels until the specified minimum, central, first and last
    pulse angles are reached.

    All arguments that take several values broadcast to a batch of
    independent trains, which are solved together.

    ``length`` counts the refocusing pulses, startup pulses included.
    ``min_flip`` is the lowest angle before the centre echo, ``centre_flip``
    the angle at it, ``max_flip`` the angle of the first and the last pulse,
    all in degrees. ``centre_echo`` is the zero-based pulse whose echo samples
    the centre of k-space (default: the middle of the train after
    ``startup_echoes``, whose echoes are not acquired). ``initial_decay`` is
    the time constant of the opening transient, in echoes.

    Returns the flip angles in degrees: ``(length,)`` for one train and
    ``(..., max(length))`` for a batch, zero past each train's last pulse.
    With ``jacobian`` also their exact derivatives, ``(..., max(length), 3)``,
    in degrees per degree of ``min_flip``, ``centre_flip`` and ``max_flip``.
    Angles given as tensors that require a gradient get one, through that
    Jacobian.

    The rise to the centre has a power of 1.5 and the rise after it is linear
    [2]_. The design does not depend on the echo spacing; for its contrast
    with relaxation use :func:`effective_te` or simulate the train.

    .. [1] Busse RF, Hariharan H, Vu A, Brittain JH. Fast spin echo sequences
       with very long echo trains: design of variable refocusing flip angle
       schedules and generation of clinical T2 contrast. Magn Reson Med.
       2006;55:1030-1037.
    .. [2] Busse RF, Brau ACS, Vu A, et al. Effects of refocusing flip angle
       modulation and view ordering in 3D fast spin echo. Magn Reson Med.
       2008;60:640-649.

    >>> flip = variable_refocusing_flips(106)
    >>> [round(float(v), 6) for v in (flip[1:55].min(), flip[55], flip[-1])]
    [25.0, 70.0, 120.0]
    """
    if _wants_gradient(min_flip, centre_flip, max_flip):
        return _busse_with_gradient(
            length,
            (min_flip, centre_flip, max_flip),
            dict(
                centre_echo=centre_echo,
                startup_echoes=startup_echoes,
                initial_decay=initial_decay,
                threads=threads,
            ),
            jacobian,
        )
    # The centre and the startup echoes shape the batch like the rest.
    every = [length, min_flip, centre_flip, max_flip, initial_decay, startup_echoes]
    if centre_echo is not None:
        every.append(centre_echo)
    shape = torch.broadcast_shapes(*(torch.as_tensor(value).shape for value in every))
    shape, lengths, wanted, decay = _prescription(
        _integers(length, "length").broadcast_to(shape),
        min_flip,
        centre_flip,
        max_flip,
        initial_decay,
    )
    startup = _integers(startup_echoes, "startup_echoes").broadcast_to(shape)
    startup = startup.reshape(-1)
    if bool((startup < 0).any()) or bool((startup >= lengths).any()):
        raise ValueError("startup_echoes must lie in [0, length)")
    if centre_echo is None:
        centres = startup + torch.div(lengths - startup - 1, 2, rounding_mode="floor")
    else:
        centres = _integers(centre_echo, "centre_echo").broadcast_to(shape)
        centres = centres.reshape(-1)
    if bool((centres <= _RAMP_START).any()) or bool((centres >= lengths - 1).any()):
        raise ValueError(
            "centre_echo must be after the sixth pulse and before the last"
        )
    trains = _Trains(lengths, centres, wanted, decay, threads)
    flip, feasible = trains.solve()
    if not bool(feasible.all()):
        missing = torch.nonzero(~feasible).reshape(-1).tolist()
        raise ValueError(
            "no Busse train meets the prescription of "
            + (
                "the train"
                if len(lengths) == 1
                else f"trains {', '.join(map(str, missing[:8]))}"
            )
        )
    flip = flip.reshape(*shape, flip.shape[-1])
    if jacobian:
        return flip, trains.jacobian().reshape(*flip.shape, 3)
    return flip


def _busse_with_gradient(length, angles, settings, jacobian: bool):
    """:func:`variable_refocusing_flips` for angles that require a gradient:
    the way back is the Jacobian the solver returns."""
    every = [length, *angles, *(v for v in settings.values() if v is not None)]
    shape = torch.broadcast_shapes(*(torch.as_tensor(v).shape for v in every))
    inputs = [torch.as_tensor(angle).broadcast_to(shape) for angle in angles]
    slopes = []

    def compute(low, middle, high):
        flip, matrix = variable_refocusing_flips(
            length,
            min_flip=low.detach(),
            centre_flip=middle.detach(),
            max_flip=high.detach(),
            jacobian=True,
            **settings,
        )
        slopes.append(matrix)

        def pull(by_flip):
            by_angles = torch.einsum("...ec,...e->c...", matrix, by_flip.to("cpu", F))
            return tuple(by_angles)

        return flip, pull

    flip = _Linked.apply(compute, *inputs)
    return (flip, slopes[0]) if jacobian else flip


def centre_echo_for_te(
    TE: float,
    length,
    ESP: float,
    *,
    first_ESP: float | None = None,
    min_flip=25.0,
    centre_flip=70.0,
    max_flip=120.0,
    startup_echoes: int = 6,
    initial_decay: float = 1.3,
    T1: float = 1000.0,
    T2: float = 100.0,
    threads: int = AUTO_THREADS,
) -> tuple[int, float]:
    """Choose the centre-echo index nearest a requested contrast-equivalent TE.

    For each eligible centre-echo index, design the corresponding Busse train
    and evaluate that echo's effective TE using :func:`effective_te`. Return
    the candidate closest to the requested TE.

    The train lengths and flip-angle parameters can broadcast to a batch of
    shot-dependent schedules sharing a single centre-echo index. A candidate
    must admit a valid design for every train, and the effective TE is
    evaluated for the first train.

    ``TE``, ``ESP``, ``first_ESP``, ``T1`` and ``T2`` (the reference tissue's)
    are in ms; the other arguments are those of
    :func:`variable_refocusing_flips`. The centre is an acquired echo.

    Returns the zero-based index of the centre pulse, startup pulses
    included (of two centres equally near, the earlier), and its
    contrast-equivalent echo time in ms.

    >>> centre, te = centre_echo_for_te(60.0, 66, 3.672, max_flip=100.0)
    >>> centre
    38
    """
    if not math.isfinite(TE) or TE <= 0:
        raise ValueError("TE must be positive and finite")
    if not (math.isfinite(T1) and math.isfinite(T2)):
        raise ValueError("the reference T1 and T2 must be finite")
    relax = relaxation(ESP, first_ESP, T1, T2)
    _, lengths, wanted, _ = _prescription(
        length, min_flip, centre_flip, max_flip, initial_decay
    )
    startup = int(_integers(startup_echoes, "startup_echoes"))
    if startup < 0:
        raise ValueError("startup_echoes must not be negative")
    # Trains asked for twice are designed once; the first stays first.
    first: dict[tuple, int] = {}
    for row, train in enumerate(torch.column_stack((lengths.to(F), wanted)).tolist()):
        first.setdefault(tuple(train), row)
    keep = torch.tensor(sorted(first.values()))
    lengths, wanted = lengths[keep], wanted[keep]
    candidates = torch.arange(max(startup, _RAMP_START + 1), int(lengths.min()) - 1)
    if not candidates.numel():
        raise ValueError("the trains are too short to have a centre echo")
    trials, shared = len(candidates), len(lengths)
    flip, feasible = _Trains(
        lengths.repeat(trials),
        candidates.repeat_interleave(shared),
        wanted.repeat(trials, 1),
        torch.full((trials * shared,), float(initial_decay), dtype=F),
        threads,
    ).solve()
    feasible = feasible.reshape(trials, shared).all(1)
    equivalent = equivalent_te(
        torch.deg2rad(flip[::shared]), candidates + 1, relax, T2, threads
    )[torch.arange(trials), candidates]
    usable = feasible & torch.isfinite(equivalent)
    if not bool(usable.any()):
        raise ValueError(
            "no centre echo gives every train a Busse design at these angles"
        )
    miss = torch.where(usable, (equivalent - TE).abs(), math.inf)
    best = int(miss.argmin())
    return int(candidates[best]), float(equivalent[best])
