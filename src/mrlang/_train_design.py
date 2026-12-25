"""Refocusing trains designed for a sequence: what pypulseqpp builds on
BlochSim's trains, here on ``mrlang.trains``.

``mrlang.trains`` is the simulation's part: the echoes of a train and the
train of prescribed echoes, in degrees and ms as ``mr.FSE``.  This is the
design's part, in the units of ``mr.design``: radians and seconds.

From pypulseqpp 0.0.111 (MIT): ``busse_train`` is ``make_busse_schedule``
(src/pypulseqpp/_busse.py), differentiable by its three angles as the train
solver is; ``pd_train`` is
``make_pd_target_schedule`` (src/pypulseqpp/_pd_target.py) with its fitted
constants.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import index
from typing import NamedTuple

import torch

from . import _trains
from ._autograd import Once
from ._tune import Tuned, tune

F = torch.float64

#: Target-signal parameters of the central and the peripheral train, in the
#: order ``first_flip_angle`` (deg), ``plateau_signal``, ``plateau_slope``,
#: ``plateau_fraction``, ``tail_signal``, ``tail_exponent``,
#: ``initial_signal``, ``initial_decay``. pypulseqpp fitted them so that
#: inverse EPG at 3.416 ms spacing, 4.162 ms to the first echo, reproduces the
#: trains read off Fig. 1 of Buonincontri et al. (Proc. ISMRM 2025, abstract
#: 566-05-007).
PD_CENTRE = (91.012, 0.371, 0.354, 0.662, 0.666, 0.842, 0.663, 0.861)
PD_PERIPHERY = (97.163, 0.508, 0.091, 0.666, 0.69, 0.907, 0.78, 0.425)
#: Default upper bound on every refocusing angle of a target-signal train
#: (degrees).
PD_MAXIMUM_ANGLE_DEG = 150.0
#: The lowest, centre and last angle of a Busse train unless others are asked
#: for (rad): 25, 70 and 120 degrees, as in Busse et al. 2008, Figure 1.
BUSSE_ANGLES = (math.radians(25.0), math.radians(70.0), math.radians(120.0))


def _integer(value, name: str) -> int:
    try:
        if isinstance(value, bool):
            raise TypeError
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def busse_train(
    length: int,
    *,
    minimum_flip_angle=BUSSE_ANGLES[0],
    centre_flip_angle=BUSSE_ANGLES[1],
    maximum_flip_angle=BUSSE_ANGLES[2],
    centre_echo: int | None = None,
    startup_echoes: int = 6,
    initial_decay: float = 1.3,
) -> torch.Tensor:
    """Construct a prescribed-PSS refocusing train with inverse EPG.

    The first and final pulses use the maximum angle. An initial asymptotic
    approach establishes the low-angle state; the pseudo-steady-state
    coherence then increases through the centre control toward the final
    control. A shooting correction enforces the actual minimum, centre and
    final angles (``mrlang.trains.variable_refocusing_flips``). The output is
    independent of echo spacing: relaxation belongs to the forward model.

    Parameters
    ----------
    length : int
        Total number of refocusing pulses, including startup pulses.
    minimum_flip_angle, centre_flip_angle, maximum_flip_angle : float or tensor
        The lowest angle before the centre, the angle at ``centre_echo`` and
        the angle of the first and the final pulse (rad), with
        ``0 < minimum < centre < maximum < pi``.  A tensor that requires a
        gradient gets one: the train is differentiable by all three.
    centre_echo : int, optional
        Zero-based pulse index, including startup pulses.  By default
        ``startup_echoes + (length - startup_echoes - 1) // 2``.
    startup_echoes : int
        Leading pulses whose echoes are not acquired; they only place the
        default centre.
    initial_decay : float
        Time constant of the opening transient (echoes).

    Returns
    -------
    Flip angles (rad), shape ``(length,)``, in double precision.
    ``torch.rad2deg`` of them is what ``mr.FSE`` and ``mrlang.trains`` take.

    Examples
    --------
    >>> import torch
    >>> angles = torch.rad2deg(busse_train(106))
    >>> [round(float(v), 6) for v in (angles.min(), angles[55], angles[-1])]
    [25.0, 70.0, 120.0]
    """
    length = _integer(length, "length")
    startup = _integer(startup_echoes, "startup_echoes")
    if length < 1 or not 0 <= startup < length:
        raise ValueError("length must be positive and 0 <= startup_echoes < length")
    centre = (
        startup + (length - startup - 1) // 2
        if centre_echo is None
        else _integer(centre_echo, "centre_echo")
    )
    if not 5 < centre < length - 1:
        raise ValueError("centre_echo must be after RF6 and before the final pulse")
    controls = torch.stack(
        [
            torch.as_tensor(angle, dtype=F).reshape(())
            for angle in (minimum_flip_angle, centre_flip_angle, maximum_flip_angle)
        ]
    )
    low, middle, high = controls.tolist()
    if not all(map(math.isfinite, (low, middle, high))) or not (
        0 < low < middle < high < math.pi
    ):
        raise ValueError("Angles must satisfy 0 < minimum < centre < maximum < pi")
    if not math.isfinite(initial_decay) or initial_decay <= 0:
        raise ValueError("initial_decay must be positive and finite")
    degrees = torch.rad2deg(controls)
    try:
        train = _trains.variable_refocusing_flips(
            length,
            min_flip=degrees[0],
            centre_flip=degrees[1],
            max_flip=degrees[2],
            centre_echo=centre,
            startup_echoes=0,
            initial_decay=float(initial_decay),
        )
    except ValueError as error:
        raise ValueError(
            "The prescribed Busse controls do not give a feasible refocusing train"
        ) from error
    return torch.deg2rad(train)


def pd_target(length: int, controls) -> torch.Tensor:
    """Target in-phase signal of one train, shape ``(length,)``.

    Echo ``x`` of ``length`` pulses, at ``u = x / (length - 1)`` along it, has
    the plateau ``plateau_signal * (1 + plateau_slope * u)``, lowered past
    ``u = plateau_fraction`` by ``(1 - tail_signal) * v ** tail_exponent`` of
    itself, ``v`` the fraction of the tail gone, plus an initial excess
    ``initial_signal - plateau_signal`` decaying with ``initial_decay`` echoes
    from the second echo.  ``controls`` are ordered as ``PD_CENTRE``.
    """
    _, level, slope, onset, tail, power, start, decay = controls
    x = torch.arange(length, dtype=F)
    u = x / (length - 1)
    v = ((u - onset) / (1 - onset)).clamp(0.0, 1.0)
    shape = 1 - (1 - tail) * v**power
    initial = torch.exp(-(x - 1) / decay)
    return level * (1 + slope * u) * shape + (start - level) * initial


def _check_pd_target(length, controls, maximum, times) -> None:
    """Refuse a count, target parameters, bound or timing out of range."""
    if length < 2:
        raise ValueError("PD trains need at least two pulses")
    first, level, _, onset, tail, power, start, decay = controls
    if (
        not all(map(math.isfinite, (*controls, maximum)))
        or not 0 < maximum < 180
        or not 0 < first <= maximum
        or not (0 < level <= 1 and 0 < start <= 1)
        or not 0 < onset < 1
        or tail < 0
        or power <= 0
        or decay <= 0
    ):
        raise ValueError(
            "PD controls require 0 < first angle <= maximum < 180 degrees, plateau "
            "and initial signals in (0, 1], a tail onset in (0, 1), and a "
            "nonnegative tail signal with positive exponent and decay"
        )
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("PD timing and reference T1/T2 must be positive and finite")


def pd_train(
    length: int,
    echo_spacing: float,
    *,
    first_echo_time: float | None = None,
    first_flip_angle: float = math.radians(PD_CENTRE[0]),
    maximum_flip_angle: float = math.radians(PD_MAXIMUM_ANGLE_DEG),
    plateau_signal: float = PD_CENTRE[1],
    plateau_slope: float = PD_CENTRE[2],
    plateau_fraction: float = PD_CENTRE[3],
    tail_signal: float = PD_CENTRE[4],
    tail_exponent: float = PD_CENTRE[5],
    initial_signal: float = PD_CENTRE[6],
    initial_decay: float = PD_CENTRE[7],
    reference_t1: float = 1.0,
    reference_t2: float = 0.1,
) -> torch.Tensor:
    """Design a PD refocusing train by relaxation-aware inverse EPG of a target signal.

    The target signal decreases from the second echo to a plateau and declines
    over a late tail (:func:`pd_target`), after the prescribed-signal design
    of Mugler et al. [1]_. Each angle in ``[0, maximum_flip_angle]`` is
    selected to minimize the echo's deviation from the target given the
    earlier pulses (``mrlang.trains.prescribed_flips``); where the required
    angle is larger than the bound, the pulse uses the bound and the echo
    falls below the target.

    Parameters
    ----------
    length : int
        Pulse count, startup pulses included; at least 2.
    echo_spacing, first_echo_time : float
        Echo spacing and excitation-to-first-echo time (s); the second is the
        first by default.
    first_flip_angle, maximum_flip_angle : float
        First refocusing angle and the bound on every angle (rad), the bound
        below pi.
    plateau_signal, plateau_slope, plateau_fraction : float
        Plateau of the target over the equilibrium magnetization, in (0, 1];
        its relative change from the first pulse to the last; and the fraction
        of the train before the tail begins, in (0, 1).
    tail_signal, tail_exponent : float
        Signal at the last pulse over the plateau there, and the power of the
        tail's decline in its own fraction of the train (2 starts it with
        zero slope).
    initial_signal, initial_decay : float
        Target at the second echo, in (0, 1], and the time constant (echoes)
        of its decay to the plateau.
    reference_t1, reference_t2 : float
        Relaxation times the inversion assumes (s).

    Returns
    -------
    Refocusing angles (rad), shape ``(length,)``, in double precision.

    Notes
    -----
    The default parameters are pypulseqpp's fit to the central train
    digitized from Fig. 1 of Buonincontri et al. [2]_; ``PD_PERIPHERY`` holds
    those of the peripheral train. They use only the published figure and do
    not reproduce its trains numerically. The inversion assumes a fully
    relaxed ideal 90-degree excitation and instantaneous CPMG pulses; finite
    pulse profiles, actual B1 and the steady state between shots need a
    forward simulation (``mr.FSE``).

    Examples
    --------
    >>> import torch
    >>> angles = torch.rad2deg(pd_train(40, 0.003416, first_echo_time=0.004162))
    >>> bool(angles.max() <= 150.0), bool(angles[4] < angles[-1])
    (True, True)

    References
    ----------
    .. [1] Mugler JP III et al. Three-dimensional spin-echo-train
       proton-density-weighted imaging using shaped signal evolutions.
       Proceedings ISMRM. 1999; abstract 1631.
    .. [2] Buonincontri G et al. Doubling the repetition time without paying
       the price: 3D Turbo Spin Echo with individually parameterized echo
       trains. Proceedings ISMRM. 2025; abstract 566-05-007.
    """
    try:
        length = _integer(length, "length")
    except ValueError as error:
        raise ValueError("PD length must be an integer") from error
    first_echo = echo_spacing if first_echo_time is None else first_echo_time
    controls = [
        math.degrees(first_flip_angle),
        plateau_signal,
        plateau_slope,
        plateau_fraction,
        tail_signal,
        tail_exponent,
        initial_signal,
        initial_decay,
    ]
    controls = [float(value) for value in controls]
    maximum = math.degrees(maximum_flip_angle)
    times = [float(t) for t in (echo_spacing, first_echo, reference_t1, reference_t2)]
    _check_pd_target(length, controls, maximum, times)
    angles, _ = _trains.prescribed_flips(
        pd_target(length, controls),
        first_flip=controls[0],
        maximum_flip=maximum,
        ESP=1e3 * times[0],
        first_ESP=1e3 * times[1],
        T1=1e3 * times[2],
        T2=1e3 * times[3],
    )
    return torch.deg2rad(angles)


# Busse angle controls fitted against a simulation of the train in its
# sequence (pypulseqpp's src/pypulseqpp/_busse_opt.py).

#: How far, in degrees, the fit may move each angle control from its
#: prescription; the maximum moves only down.
_REACH_DEG = 20.0
#: The smallest gap, in degrees, between consecutive angle controls.
_GAP_DEG = 5.0
#: The signed contrast each B1 case may lose, relative to the prescription.
_CONTRAST_LOSS = 0.045
#: The reference tissue of the contrast-equivalent echo time (ms).
_REFERENCE_MS = (1000.0, 100.0)


def psf_forms(echo_map, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Energy and squared-radius forms of the point-spread function of an
    echo ordering: ``signal @ energy @ signal`` is the energy of the image of
    a point whose k-space is weighted by the echoes' signals, and ``signal @
    moment @ signal`` that energy times the squared distance from the point.

    ``echo_map`` is a phase/partition plane of acquired echo indices, -1 for
    points not sampled; ``length`` the number of acquired echoes.  Distances
    are in voxels.  The plane is cut to its inscribed ellipse with a 5 %
    cosine taper, as in pypulseqpp's ``psf_weights``.  A point not sampled
    takes the signal of the nearest sampled one.  pypulseqpp interpolates
    linearly between the sampled points of a Delaunay triangulation there
    (SciPy's Qhull), which mrlang does not have: for a fully sampled plane the
    forms are the same, for an undersampled one they differ.

    Returns two ``(length, length)`` tensors in double precision.
    """
    plane = torch.as_tensor(echo_map).detach().to("cpu", torch.int64)
    if plane.ndim != 2:
        raise ValueError("echo_map is a plane of echo indices")
    rows, columns = plane.shape
    sampled = plane >= 0
    if min(rows, columns) < 3 or int(sampled.sum()) < 4:
        raise ValueError(
            "Busse PSF optimization needs a two-dimensional encoding plane"
        )
    if int(plane.max()) >= length:
        raise ValueError("echo_map holds an echo index beyond the acquired echoes")
    y, z = torch.meshgrid(
        torch.arange(rows, dtype=F), torch.arange(columns, dtype=F), indexing="ij"
    )
    radius = torch.hypot(
        (y - rows // 2) / (rows / 2), (z - columns // 2) / (columns / 2)
    )
    keep = radius < 1
    echo = plane.clone()
    missing = keep & ~sampled
    if bool(missing.any()):
        points = torch.stack((y[sampled], z[sampled]), dim=1).float()
        echoes = plane[sampled]
        wanted = torch.stack((y[missing], z[missing]), dim=1).float()
        share = max(1, (1 << 24) // len(points))
        nearest = torch.cat(
            [torch.cdist(part, points).argmin(1) for part in wanted.split(share)]
        )
        echo[missing] = echoes[nearest]
    aperture = 0.5 * (1 + torch.cos(math.pi * ((radius - 0.95) / 0.05).clamp(0, 1)))
    basis = torch.zeros((rows, columns, length), dtype=F)
    basis[y[keep].long(), z[keep].long(), echo[keep]] = aperture[keep]
    flat = basis.reshape(-1, length)
    energy = flat.T @ flat
    psf = torch.fft.ifft2(
        torch.fft.ifftshift(basis, dim=(0, 1)), dim=(0, 1), norm="ortho"
    )
    dy = torch.fft.fftfreq(rows, dtype=F) * rows
    dz = torch.fft.fftfreq(columns, dtype=F) * columns
    displacement = (dy[:, None] ** 2 + dz[None, :] ** 2).reshape(-1, 1)
    flat = psf.reshape(-1, length)
    moment = (flat.conj().T @ (displacement * flat)).real
    return energy, moment


def _psf_radius(signal, energy_form, moment_form) -> torch.Tensor:
    """RMS radius of the point-spread function per tissue, ``signal`` being
    ``(tissues, echoes)``."""
    energy = torch.einsum("ti,ij,tj->t", signal, energy_form, signal).clamp(min=1e-20)
    moment = torch.einsum("ti,ij,tj->t", signal, moment_form, signal).clamp(min=0)
    return torch.sqrt(moment / energy)


def _echo_magnitudes(
    flips, esp, first, tr, t1_ms, t2_ms, b1_scales, repetitions
) -> torch.Tensor:
    """Echo magnitudes ``(scales, tissues, echoes)`` of a train (rad) in its
    sequence: the first echo at ``first``, then one every ``esp``, repeated
    every ``tr`` (s); the last of ``repetitions`` trains, or the steady state
    with ``"auto"``.  Every order a train of this length reaches is kept."""
    from ._sequences import EPGSequence, Train

    count = len(flips)
    train = Train().pulse(math.pi / 2, math.pi / 2)
    for pulse in range(count):
        half = 0.5 * (first if pulse == 0 else esp)
        train.wait(half).dephase()
        train.pulse(flips[pulse], 0.0)
        train.dephase().wait(half).sample(0.0)
    train.wait(tr - first - esp * (count - 1))
    sequence = EPGSequence(train, states=2 * count + 1, repetitions=repetitions)
    tissues, scales = len(t1_ms), len(b1_scales)
    signal = sequence(
        torch.tensor(list(t1_ms) * scales, dtype=torch.float32),
        torch.tensor(list(t2_ms) * scales, dtype=torch.float32),
        B1=torch.tensor(b1_scales, dtype=torch.float32).repeat_interleave(tissues),
    )
    return signal.abs().to(F).T.reshape(scales, tissues, count)


class _HeldTE(Once):
    """The Busse train (rad) of a centre and a maximum angle (deg) whose
    minimum angle is the one that holds the contrast-equivalent echo time at
    its centre echo, and that minimum (deg).  The way back is the train's
    Jacobian with the minimum's own slopes, which the held echo time gives."""

    @staticmethod
    def forward(ctx, pair, problem):
        length, centre, decay, esp_ms, first_ms, target_ms, memory = problem
        middle, high = pair.tolist()

        def tried(low):
            train, jacobian = _trains.variable_refocusing_flips(
                length,
                min_flip=low,
                centre_flip=middle,
                max_flip=high,
                centre_echo=centre,
                startup_echoes=0,
                initial_decay=decay,
                jacobian=True,
            )
            times, slopes = _trains.effective_te(
                train[: centre + 1],
                esp_ms,
                first_ESP=first_ms,
                T1=_REFERENCE_MS[0],
                T2=_REFERENCE_MS[1],
                flip_tangents=jacobian[: centre + 1].T,
            )
            return train, jacobian, float(times[-1]) - target_ms, slopes[:, -1]

        low = memory[0]
        state = tried(low)
        for _ in range(30):
            if abs(state[2]) < 1e-10:
                break
            move = -state[2] / float(state[3][0])
            # A step is halved until its train exists and misses by less.
            for _ in range(12):
                try:
                    trial = tried(low + move)
                except ValueError:
                    trial = None
                if trial is not None and abs(trial[2]) < abs(state[2]):
                    break
                move *= 0.5
            else:
                break
            low, state = low + move, trial
        if abs(state[2]) > 1e-7:
            raise ValueError(
                "no minimum angle holds the echo time at these centre and maximum "
                "angles"
            )
        memory[0] = low
        train, jacobian, _, slopes = state
        ctx.save_for_backward(jacobian, slopes)
        return torch.deg2rad(train), torch.tensor(low, dtype=F)

    @staticmethod
    def backward(ctx, by_train, by_low):
        jacobian, slopes = ctx.saved_tensors
        d_low = -slopes[1:] / slopes[0]
        d_train = math.radians(1.0) * (jacobian[:, 1:] + jacobian[:, :1] * d_low)
        result = d_train.T @ by_train
        if by_low is not None:
            result = result + d_low * by_low
        return result, None


class FittedBusse(NamedTuple):
    """What :func:`fit_busse` returns."""

    #: The train (rad), shape ``(length,)``.
    flip: torch.Tensor
    #: Its minimum, centre and maximum angle (rad).
    controls: torch.Tensor
    #: Its RF energy (the sum of squared angles) and the mean RMS radius of
    #: its point-spread function, both over the prescribed train's.
    energy: float
    radius: float
    #: The least of its signed contrasts over the B1 cases, over the
    #: prescribed train's: 1 keeps the contrast.
    contrast: float
    #: The contrast-equivalent echo time at its centre echo (s).
    effective_te: float
    #: What the search did (``mr.design.Tuned``).
    tuned: Tuned


def fit_busse(
    length: int,
    *,
    echo_spacing: float,
    first_echo_time: float,
    repetition_time: float,
    t1: Sequence[float],
    t2: Sequence[float],
    b1_scales: Sequence[float],
    contrast_pair: tuple[int, int],
    echo_map=None,
    forms: tuple[torch.Tensor, torch.Tensor] | None = None,
    minimum_flip_angle: float = math.radians(25.0),
    centre_flip_angle: float = math.radians(70.0),
    maximum_flip_angle: float = math.radians(120.0),
    centre_echo: int | None = None,
    startup_echoes: int = 6,
    initial_decay: float = 1.3,
    effective_te: float | None = None,
    repetitions: int | str = 8,
    iters: int = 60,
    step: float = 0.05,
    starts: int = 1,
) -> FittedBusse:
    """Fit the angles of a Busse train for low RF energy and a narrow
    point-spread function, with the train simulated in its sequence.

    The problem is pypulseqpp's ``fit_busse_schedule``.  What is lowered is
    the train's RF energy (the sum of its squared angles) plus the mean RMS
    radius of the point-spread function of ``echo_map`` over the tissues and
    B1 cases, each relative to the prescribed train's.  Each angle control
    moves at most 20 degrees from its prescription, the maximum only down, so
    no fitted train plays above the prescribed maximum; consecutive controls
    stay 5 degrees apart.  The fit holds

    - the contrast-equivalent echo time at the centre echo at
      ``effective_te``, or at the prescribed train's (reference tissue of 1 s
      and 0.1 s, ``mrlang.trains.effective_te``);
    - the RF energy within the prescribed train's;
    - each B1 case's signed contrast (bright minus dark) at the centre echo
      within 4.5 % of the prescribed train's.

    The search is :func:`tune`, on the shared optimizers, where pypulseqpp
    calls SciPy's SLSQP.  A descent with barriers cannot stay inside a band
    of a tenth of a millisecond, which is what pypulseqpp allows the echo
    time, so the echo time is held exactly instead: the centre and the
    maximum angle are searched, and the minimum angle is solved for at each
    step (Newton steps on the exact derivative).  The signal is
    ``mr.EPGSequence`` on the train with all its orders, differentiated
    backward; the train by its angles through its own Jacobian.

    Parameters
    ----------
    length : int
        Refocusing pulses, startup pulses included.
    echo_spacing, first_echo_time, repetition_time : float
        Seconds.
    t1, t2 : sequences of float
        The tissues (s).
    b1_scales : sequence of float
        Transmit scales every tissue is simulated at.
    contrast_pair : (int, int)
        The bright and the dark tissue of the contrast that is kept.
    echo_map : plane of int, or ``forms``
        The acquired echo index of every phase/partition point, -1 where not
        sampled, counted after the startup pulses (:func:`psf_forms`); or the
        two forms themselves, for a point-spread model of the caller's.
    minimum_flip_angle, centre_flip_angle, maximum_flip_angle, centre_echo,
    startup_echoes, initial_decay
        The prescription, as for :func:`busse_train`.
    effective_te : float, optional
        Echo time to hold (s); the prescribed train's by default.
    repetitions : int or "auto"
        Trains played before the one that counts; ``"auto"`` is the steady
        state itself and takes about eight times as long.
    iters, step, starts
        As for :func:`tune`.

    Returns
    -------
    FittedBusse
        Never worse than the prescription within the limits: the search keeps
        the best train that respects them, and the prescribed one does.
    """
    length = _integer(length, "length")
    startup = _integer(startup_echoes, "startup_echoes")
    if length < 1 or not 0 <= startup < length:
        raise ValueError("length must be positive and 0 <= startup_echoes < length")
    centre = (
        startup + (length - startup - 1) // 2
        if centre_echo is None
        else _integer(centre_echo, "centre_echo")
    )
    if not 5 < centre < length - 1:
        raise ValueError("centre_echo must be after RF6 and before the final pulse")
    if (echo_map is None) == (forms is None):
        raise ValueError("give echo_map or forms")
    acquired = length - startup
    energy_form, moment_form = psf_forms(echo_map, acquired) if forms is None else forms
    energy_form, moment_form = energy_form.to(F), moment_form.to(F)
    if energy_form.shape != (acquired, acquired) or moment_form.shape != (
        acquired,
        acquired,
    ):
        raise ValueError("the forms are (acquired echoes, acquired echoes)")
    bright, dark = contrast_pair
    t1_ms, t2_ms = [1e3 * float(t) for t in t1], [1e3 * float(t) for t in t2]
    scales = [float(scale) for scale in b1_scales]
    prescribed = [
        math.degrees(float(angle))
        for angle in (minimum_flip_angle, centre_flip_angle, maximum_flip_angle)
    ]
    decay = float(initial_decay)
    esp_ms, first_ms = 1e3 * echo_spacing, 1e3 * first_echo_time

    def parts(flips):
        """RF energy, mean radius and contrasts of a train (rad)."""
        signal = _echo_magnitudes(
            flips,
            echo_spacing,
            first_echo_time,
            repetition_time,
            t1_ms,
            t2_ms,
            scales,
            repetitions,
        )
        radius = _psf_radius(
            signal[:, :, startup:].reshape(-1, acquired), energy_form, moment_form
        )
        contrast = signal[:, bright, centre] - signal[:, dark, centre]
        return (flips**2).sum(), radius.mean(), contrast

    baseline = busse_train(
        length,
        minimum_flip_angle=minimum_flip_angle,
        centre_flip_angle=centre_flip_angle,
        maximum_flip_angle=maximum_flip_angle,
        centre_echo=centre,
        startup_echoes=0,
        initial_decay=decay,
    )
    budget, reference_radius, reference_contrast = parts(baseline)
    if not bool(torch.isfinite(reference_contrast).all()) or reference_radius <= 0:
        raise ValueError("The prescribed model contrast must be finite")
    contrast_scale = reference_contrast.abs().clamp(min=1e-8)
    if effective_te is None:
        target_ms = float(
            _trains.effective_te(
                torch.rad2deg(baseline[: centre + 1]),
                esp_ms,
                first_ESP=first_ms,
                T1=_REFERENCE_MS[0],
                T2=_REFERENCE_MS[1],
            )[-1]
        )
    else:
        target_ms = 1e3 * float(effective_te)
    memory = [prescribed[0]]
    problem = (length, centre, decay, esp_ms, first_ms, target_ms, memory)
    cache: dict = {}

    def played(values):
        """The train of a centre and a maximum angle, and what it gives."""
        # The score and every limit of one step ask for the same train.
        leaves = (values["centre"], values["maximum"])
        held = cache.get("leaves", (None, None))
        if held[0] is not leaves[0] or held[1] is not leaves[1]:
            pair = torch.rad2deg(torch.stack(leaves))
            flips, low = _HeldTE.apply(pair, problem)
            cache.update(leaves=leaves, value=(flips, low, *parts(flips)))
        return cache["value"]

    def score(values):
        _, _, energy, radius, _ = played(values)
        return -(energy / budget + radius / reference_radius)

    low_deg = [max(angle - _REACH_DEG, 1.0) for angle in prescribed]
    high_deg = [prescribed[0] + _REACH_DEG, prescribed[1] + _REACH_DEG, prescribed[2]]
    reach = high_deg[0] - low_deg[0]
    limits = {
        "energy": lambda v: played(v)[2] / budget,
        "contrast": lambda v: (reference_contrast - played(v)[4])
        / (contrast_scale * _CONTRAST_LOSS),
        "minimum above its reach": lambda v: (high_deg[0] - played(v)[1]) / reach,
        "minimum below its reach": lambda v: (played(v)[1] - low_deg[0]) / reach,
        "minimum to centre": lambda v: (played(v)[1] + _GAP_DEG)
        / torch.rad2deg(v["centre"]),
        "centre to maximum": lambda v: (torch.rad2deg(v["centre"]) + _GAP_DEG)
        / torch.rad2deg(v["maximum"]),
    }
    tuned = tune(
        score,
        {"centre": math.radians(prescribed[1]), "maximum": math.radians(prescribed[2])},
        {
            "centre": (math.radians(low_deg[1]), math.radians(high_deg[1])),
            "maximum": (math.radians(low_deg[2]), math.radians(high_deg[2])),
        },
        limits=limits,
        iters=iters,
        step=step,
        starts=starts,
    )
    with torch.no_grad():
        flips, low, energy, radius, contrast = played(
            {name: value.detach() for name, value in tuned.values.items()}
        )
    controls = torch.stack(
        [torch.deg2rad(low), tuned.values["centre"], tuned.values["maximum"]]
    ).to(F)
    kept = float((1 + (contrast - reference_contrast) / contrast_scale).min())
    return FittedBusse(
        flip=flips.detach(),
        controls=controls.detach(),
        energy=float(energy / budget),
        radius=float(radius / reference_radius),
        contrast=kept,
        effective_te=1e-3 * target_ms,
        tuned=tuned,
    )
