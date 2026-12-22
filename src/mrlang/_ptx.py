"""Pulses designed against maps: small-tip pulses on any gradient, for one
transmit channel or several, static shims, and spokes.

The design of pypulseqpp's parallel-transmit tools
(``src/pypulseqpp/_ptx.py`` and ``src/cpp/bindings/ptx.cpp``, which follow
SigPy's ``sigpy.mri.rf.ptx`` and ``shim``; Grissom et al., Magn Reson Med
56:620, 2006, for the spatial-domain design and Setsompop et al., Magn Reson
Med 59:908, 2008, for magnitude least squares), with two things taken from
mrlang instead of copied:

* the model.  pypulseqpp writes the small-tip response out as a sum of
  phasors; here it is the pulse simulator itself, ``mr.spinors``, played on
  the pulse scaled down to a flip so small that the response is linear, with
  the adjoint from its own backward pass.  The design therefore holds no
  physics, follows whatever the simulator models (the turn of the gradient
  within a sample, which the sum of phasors leaves out, off-resonance, maps,
  a raster that changes), and excites the pattern where the simulator shows
  it.
* the solver: ``mr.cg`` on the normal equations.

A static shim has one unknown per channel and a spokes pulse one per
channel and spoke, so their least squares are small dense systems solved
directly (``torch.linalg``), as in pypulseqpp.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

#: The flip, in radians, at which the simulator is asked for the small-tip
#: response: the transverse magnetization of a flip ``t`` is ``sin t``, so
#: the response is linear to ``t^2 / 6``, two parts in a billion.
_SMALL = 1e-4


def _response(gradient, dt, positions, maps, off_resonance, on, weight):
    """The small-tip response as a linear operator: the flip per sample of
    each channel, in radians, to the transverse magnetization at each
    position, times the root of its weight."""
    from ._pulse import spinors
    from ._torchop import TorchOp
    from .design import GAMMA

    channels, samples = maps.shape[0], gradient.shape[0]
    unit = 2.0 * math.pi * GAMMA * dt  # radians of flip per tesla and sample
    reach = float(maps.abs().amax())
    root = None if weight is None else weight.sqrt()

    def forward(flips):
        # The largest flip these samples could add up to anywhere.
        size = float(flips.detach().abs().sum(dim=1).amax()) * reach
        shrink = _SMALL / size if size > 0 else 1.0
        b1 = flips.new_zeros((channels, samples))
        b1[:, on] = flips * (shrink / unit)
        a, b = spinors(
            b1,
            dt,
            gradient=gradient,
            positions=positions,
            off_resonance=off_resonance,
            maps=maps,
        )
        moved = -2.0 * (a * b).conj() / shrink
        return moved if root is None else moved * root

    return TorchOp(
        forward,
        (channels, int(on.sum())),
        (positions.shape[0],),
        name="small-tip response",
    )


def small_tip(
    target,
    gradient,
    dt: float,
    positions,
    *,
    maps=None,
    off_resonance=None,
    active=None,
    weight=None,
    regularization: float = 0.0,
    magnitude_only: bool = False,
    iters: int = 30,
    tol: float = 1e-6,
    rounds: int = 10,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """The small-tip pulse that best excites a pattern at given positions,
    for one transmit channel or one waveform per channel.

    Least squares between the pattern and the small-tip response of the
    pulse (the spatial-domain design of Grissom et al., Magn Reson Med 2006),
    solved by ``mr.cg``.  The response is ``mr.spinors`` on the pulse scaled
    down to a tiny flip, so whatever the simulator plays is in the design:
    the gradient, off-resonance over the pulse's length, and what each
    channel reaches where.  The settings are those of pypulseqpp's
    ``ptx.design`` (``src/cpp/bindings/ptx.cpp``), called by its
    ``make_2d_selective_pulse(b1_maps=...)``.

    Parameters
    ----------
    target : tensor ``(points,)``, real or complex
        The flip wanted at each position, in radians, with the phase of the
        pulse that would make it: a real target is what a real pulse of that
        flip leaves, ``Mxy = -i sin(target)``.  Small-tip: the result is
        accurate while the flips stay below 30 to 60 degrees.
    gradient : tensor ``(samples,)`` or ``(samples, 3)``, in T/m
        What is played under the pulse, on the pulse's raster.  Whatever it
        leaves at the end is part of the pattern's phase: close the
        trajectory or rephase after the pulse.
    dt : float
        Seconds per sample.
    positions : tensor ``(points,)`` or ``(points, 3)``, in metres
    maps : complex tensor ``(channels, points)``, optional
        What each channel makes of its waveform at each position, 1 being
        the nominal field.  The result is then ``(channels, samples)``.
    off_resonance : tensor ``(points,)``, in Hz, optional
    active : boolean tensor ``(samples,)``, optional
        Where the pulse may play; it is zero elsewhere.
    weight : tensor ``(points,)``, optional
        How much each position counts, 0 for positions that are free.
    regularization : float
        Weight of the pulse's power against the error: the squared flip per
        sample, summed over samples and channels, against the squared error
        summed over positions, both in radians squared.  (pypulseqpp's is
        this one times ``(2 pi dt)^2``, its waveforms being in Hz.)
    magnitude_only : bool
        Leave the phase of the pattern free: after the first solve the
        target takes the phase the pulse reached, ``rounds`` times, each
        solve starting from the last (magnitude least squares).
    iters, tol
        Steps of conjugate gradients per solve, and the residual, relative
        to the right-hand side, at which a solve stops early.

    Returns
    -------
    tensor ``(samples,)``, or ``(channels, samples)`` with ``maps``, in tesla

    Notes
    -----
    The design runs in single precision, the precision of mrlang's solvers
    on PyTorch operators.  One step costs two plays of the pulse over all
    positions.
    """
    from ._solvers import cg
    from .design import GAMMA

    wave = torch.as_tensor(gradient, dtype=torch.float32)
    samples = wave.shape[0]
    if wave.ndim not in (1, 2) or (wave.ndim == 2 and wave.shape[1] != 3):
        raise ValueError("a gradient is (samples,) or (samples, 3)")
    places = torch.as_tensor(positions, dtype=torch.float32)
    if places.ndim != wave.ndim or (places.ndim == 2 and places.shape[1] != 3):
        raise ValueError(
            "positions are (points,) under a gradient (samples,), "
            "and (points, 3) under a gradient (samples, 3)"
        )
    points = places.shape[0]
    wanted = torch.as_tensor(target)
    if wanted.shape != (points,):
        raise ValueError("the target has one value per position")
    # A pulse along x of flip t leaves Mxy = -i t.
    wanted = -1j * wanted.to(torch.complex64)
    if maps is None:
        reached = torch.ones((1, points), dtype=torch.complex64)
    else:
        reached = torch.as_tensor(maps).to(torch.complex64)
        if reached.ndim != 2 or reached.shape[1] != points:
            raise ValueError("maps are (channels, points)")
    if not bool(reached.abs().amax() > 0):
        raise ValueError("the maps are zero everywhere")
    detuning = None
    if off_resonance is not None:
        detuning = torch.as_tensor(off_resonance, dtype=torch.float32)
        if detuning.shape != (points,):
            raise ValueError("off_resonance has one value per position")
    on = torch.ones(samples, dtype=torch.bool)
    if active is not None:
        on = torch.as_tensor(active, dtype=torch.bool)
        if on.shape != (samples,) or not bool(on.any()):
            raise ValueError("active marks every sample, and at least one is on")
    counts = None
    if weight is not None:
        counts = torch.as_tensor(weight, dtype=torch.float32)
        if counts.shape != (points,) or bool((counts < 0).any()):
            raise ValueError("weight has one value per position, none negative")
    if regularization < 0 or iters < 1 or rounds < 0:
        raise ValueError("regularization and rounds are not negative, iters at least 1")

    with torch.no_grad():
        model = _response(wave, dt, places, reached, detuning, on, counts)
        root = None if counts is None else counts.sqrt()
        flips = None
        for round_ in range(1 + (rounds if magnitude_only else 0)):
            if round_:
                got = model(flips)
                if root is not None:
                    got = got / root.clamp_min(1e-30)
                size = got.abs()
                turn = torch.where(size > 0, got / size.clamp_min(1e-30), 1.0 + 0j)
                wanted = wanted.abs() * turn
            aim = wanted if root is None else wanted * root
            flips = cg(
                model.N,
                model.H(aim),
                lam=regularization,
                x0=flips,
                iters=iters,
                tol=tol,
                check=1,
            )
    b1 = torch.zeros((reached.shape[0], samples), dtype=dtype)
    b1[:, on] = (flips / (2.0 * math.pi * GAMMA * dt)).to(dtype)
    return b1 if maps is not None else b1[0]


def rf_shim(
    maps,
    mask=None,
    *,
    target=1.0,
    regularization: float = 0.0,
    tolerance: float = 1e-6,
    rounds: int = 100,
) -> torch.Tensor:
    """One complex weight per transmit channel so that the combined field
    has the magnitude asked for, its phase left free.

    pypulseqpp's ``calc_rf_shim`` (``src/pypulseqpp/_ptx.py``) with its
    ``rf_shim``, ``magnitude_fit`` and ``Columns::fit``
    (``src/cpp/bindings/ptx.cpp``), which follow SigPy's
    ``sigpy.mri.rf.shim``: magnitude least squares by exchanging the
    target's phase for the one reached, started from the most efficient
    drive (the leading eigenvector of the maps' normal matrix, by 200 power
    iterations from equal weights).

    Parameters
    ----------
    maps : complex tensor ``(channels, *grid)``
        The field of each channel, in any unit shared by all.
    mask : boolean tensor ``grid``, optional
        Where the field counts: by default wherever a channel reaches.
    target : float or tensor ``grid``
        The magnitude wanted, in the maps' unit.
    regularization : float
        Weight on the summed squared weights.
    tolerance, rounds
        The fit stops when its cost moves by less than ``tolerance`` of
        itself, or after ``rounds`` exchanges.

    Returns
    -------
    complex tensor ``(channels,)``
    """
    fields = torch.as_tensor(maps).to(torch.complex128)
    if fields.ndim < 2:
        raise ValueError("maps are (channels, *grid)")
    grid = fields.shape[1:]
    if mask is None:
        inside = (fields != 0).any(dim=0)
    else:
        inside = torch.as_tensor(mask, dtype=torch.bool)
    if inside.shape != grid or not bool(inside.any()):
        raise ValueError(f"the mask is boolean, of shape {tuple(grid)}, and not empty")
    if regularization < 0 or rounds < 0:
        raise ValueError("regularization and rounds are not negative")
    magnitude = torch.as_tensor(target, dtype=torch.float64).broadcast_to(grid)[inside]
    columns = fields[:, inside].T.contiguous()  # (positions, channels)
    normal = columns.conj().T @ columns
    drive = torch.ones(columns.shape[1], dtype=torch.complex128)
    for _ in range(200):
        following = normal @ drive
        size = torch.linalg.vector_norm(following)
        if not bool(size > 0):
            break
        drive = following / size
    return _magnitude_fit(
        columns, magnitude, columns @ drive, regularization, tolerance, rounds
    )[0]


def _phasor(values: torch.Tensor) -> torch.Tensor:
    size = values.abs()
    return torch.where(size > 0, values / size.clamp_min(1e-300), 1.0 + 0j)


def _fit(columns, wanted, ridge):
    """``Columns::fit``: least squares with a ridge by the normal equations,
    steadied as there by a ridge of 1e-12 of the mean diagonal for a channel
    that reaches nothing."""
    count = columns.shape[1]
    normal = columns.conj().T @ columns
    normal = normal + ridge * torch.eye(count, dtype=normal.dtype)
    mean = float(normal.diagonal().real.sum()) / count
    normal = normal + 1e-12 * max(mean, 1e-300) * torch.eye(count, dtype=normal.dtype)
    factor, info = torch.linalg.cholesky_ex(normal)
    if int(info) != 0:
        raise ValueError("the normal equations are not positive definite")
    return torch.cholesky_solve((columns.conj().T @ wanted)[:, None], factor)[:, 0]


def _cost(columns, wanted, weights, ridge) -> float:
    error = torch.linalg.vector_norm(columns @ weights - wanted) ** 2
    return float(error + ridge * torch.linalg.vector_norm(weights) ** 2)


def _magnitude_fit(columns, magnitude, seed, ridge, tolerance, rounds):
    """``magnitude_fit``: the weights, and the target at the phase finally
    settled on."""
    wanted = magnitude * _phasor(seed)
    weights = _fit(columns, wanted, ridge)
    cost = _cost(columns, wanted, weights, ridge)
    for _ in range(rounds):
        wanted = magnitude * _phasor(columns @ weights)
        weights = _fit(columns, wanted, ridge)
        following = _cost(columns, wanted, weights, ridge)
        settled = abs(cost - following) <= tolerance * cost
        cost = following
        if settled:
            break
    return weights, wanted


def _spoke_columns(fields, places, where):
    """``spoke_columns``: ``S[c, s] exp(-2 pi i x_s . k_j)``, spoke-major:
    column ``j * channels + c``."""
    turn = torch.exp(-2j * math.pi * (places @ where.T))  # (positions, spokes)
    columns = turn[:, :, None] * fields.T[:, None, :]
    return columns.reshape(places.shape[0], -1)


def _choose_spokes(fields, places, magnitude, candidates, count, ridge, tolerance):
    """The greedy search of pypulseqpp's ``ptx.spokes``
    (``src/cpp/bindings/ptx.cpp``; Grissom et al., Magn Reson Med 68:1553,
    2012): from one spoke at the centre of k-space, add the candidate whose
    own least-squares fit to what is left is largest, alternately before and
    after the spokes already chosen, refitting all weights by magnitude
    least squares each time.  Returns the spokes in play order ``(count, 2)``
    and their weights ``(channels, count)``.
    """
    channels, positions = fields.shape
    chosen = [torch.zeros(2, dtype=torch.float64)]
    taken = torch.zeros(len(candidates), dtype=torch.bool)
    seed = torch.ones(positions, dtype=torch.complex128)
    # Every candidate has the same normal matrix, its phasors having size 1.
    normal = fields.conj() @ fields.T
    mean = float(normal.diagonal().real.sum()) / channels
    normal = normal + 1e-12 * max(mean, 1e-300) * torch.eye(channels)
    round_ = 0
    while True:
        columns = _spoke_columns(fields, places, torch.stack(chosen))
        weights, wanted = _magnitude_fit(
            columns, magnitude, seed, ridge, tolerance, 100
        )
        seed = wanted
        if len(chosen) == count:
            break
        left = wanted - columns @ weights
        factor, info = torch.linalg.cholesky_ex(normal)
        if int(info) != 0:
            raise ValueError("the normal equations are not positive definite")
        score = torch.full((len(candidates),), -1.0, dtype=torch.float64)
        # About 32 MiB of phasors at a time.
        chunk = max(1, 2_000_000 // positions)
        for start in range(0, len(candidates), chunk):
            some = candidates[start : start + chunk]
            turn = torch.exp(2j * math.pi * (some @ places.T))  # conjugated
            carried = (turn * left) @ fields.conj().T  # (candidates, channels)
            fit = torch.cholesky_solve(carried.T.contiguous(), factor)
            score[start : start + chunk] = torch.linalg.vector_norm(fit, dim=0)
        score[taken] = -1.0
        best = int(torch.argmax(score))
        taken[best] = True
        # Alternate ends, so the trajectory grows outward from the centre.
        if round_ % 2:
            chosen.append(candidates[best])
        else:
            chosen.insert(0, candidates[best])
        round_ += 1
    return torch.stack(chosen), weights.reshape(count, channels).T.contiguous()


def _shortest_trapezoid(area, max_grad, max_slew, raster):
    """PyPulseq's ``calculate_shortest_params_for_area``
    (``pypulseq/make_trapezoid.py``): amplitude, ramp and flat time of the
    shortest trapezoid of an area on the raster, the two ramps alike."""
    rise = max(math.ceil(math.sqrt(abs(area) / max_slew) / raster) * raster, raster)
    amplitude = area / rise
    whole = rise
    if abs(amplitude) > max_grad + 1e-9:  # in Hz/m, PyPulseq's eps
        whole = math.ceil(abs(area) / max_grad / raster) * raster
        amplitude = area / whole
        rise = max(math.ceil(abs(amplitude) / max_slew / raster) * raster, raster)
    return amplitude, rise, whole - rise


class Spokes(NamedTuple):
    """What :func:`spokes` returns."""

    #: One waveform per channel ``(channels, samples)``, in tesla, on the
    #: pulse's raster.
    b1: torch.Tensor
    #: The gradient at the middle of each sample of the pulse ``(samples,
    #: 3)``, in T/m: the two in-plane axes with the blips, then the slice
    #: axis with its lobes of alternating sign.
    gradient: torch.Tensor
    #: The same gradient as corner points, for the three axes: times in
    #: seconds from the pulse's start and the amplitude at each, in T/m.  An
    #: in-plane axis without blips has one point.
    corners: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    #: Where the spokes stand in excitation k-space ``(count, 2)``, in
    #: cycles/m and in the order played.
    kspace: torch.Tensor
    #: The weight of each channel on each spoke ``(channels, count)``, in
    #: radians.
    weights: torch.Tensor
    #: Areas in T s/m, per axis, of what must follow the pulse: the way back
    #: to the centre of k-space in plane, and the slice rephaser.
    rephase: torch.Tensor


def spokes(
    flip: float,
    maps,
    fov,
    thickness: float,
    *,
    max_grad: float,
    max_slew: float,
    count: int = 3,
    mask=None,
    resolution: float | None = None,
    time_bandwidth: float = 4.0,
    regularization: float = 0.0,
    dt: float = 1e-6,
    grad_dt: float = 10e-6,
    dtype: torch.dtype = torch.complex128,
) -> Spokes:
    """A slice-selective pulse that evens the flip in the slice over several
    transmit channels: a few slice-selective subpulses ("spokes"), each with
    its own weight per channel, with in-plane blips between them.

    pypulseqpp's ``make_spokes_pulse`` (``src/pypulseqpp/_ptx.py``) with the
    greedy search of its ``ptx.spokes`` (``src/cpp/bindings/ptx.cpp``), after
    Grissom et al., Magn Reson Med 68:1553, 2012: the spokes are chosen one
    at a time from a grid in excitation k-space, and the weights are fitted
    by magnitude least squares to a uniform flip over the mask.  Each spoke
    is a small-tip SLR pulse on the flat top of a lobe of the alternating
    slice gradient.  The trapezoids are PyPulseq's shortest ones
    (``pypulseq/make_trapezoid.py``).

    Parameters
    ----------
    flip : float
        The flip wanted over the mask, in radians (small-tip).
    maps : complex tensor ``(channels, nx, ny)``
        What each channel reaches in the slice, 1 being the nominal field.
    fov : float or pair
        In-plane field of view of the maps, in metres, centred.
    thickness : float
        Thickness of the slice, in metres.
    max_grad, max_slew
        Limits in T/m and T/m/s.
    count : int
        Number of spokes, one of them at the centre of k-space.
    mask : boolean tensor ``(nx, ny)``, optional
        Where the flip counts: everywhere by default.
    resolution : float, optional
        The finest in-plane scale the spokes may encode, in metres: an
        eighth of the smaller field of view by default.  Candidates span
        ``1 / resolution`` at a pitch of ``1 / fov``.
    time_bandwidth : float
        Of each spoke's slice profile.
    regularization : float
        Weight on the summed squared spoke weights.
    dt, grad_dt
        Rasters of the pulse and of the gradient's corner points, in seconds.

    Returns
    -------
    Spokes
    """
    from . import _slr
    from .design import GAMMA, _interp

    fields = torch.as_tensor(maps).to(torch.complex128)
    if fields.ndim != 3:
        raise ValueError("maps are (channels, nx, ny)")
    grid = tuple(fields.shape[1:])
    extent = (float(fov),) * 2 if isinstance(fov, int | float) else tuple(fov)
    if len(extent) != 2 or min(extent) <= 0 or thickness <= 0:
        raise ValueError("the field of view is one or two positive sizes")
    if mask is None:
        inside = torch.ones(grid, dtype=torch.bool)
    else:
        inside = torch.as_tensor(mask, dtype=torch.bool)
    if inside.shape != grid or not bool(inside.any()):
        raise ValueError(f"the mask is boolean, of shape {grid}, and not empty")
    axes = [
        (torch.arange(n, dtype=torch.float64) - (n - 1) / 2.0) * (e / n)
        for n, e in zip(grid, extent, strict=True)
    ]
    x, y = torch.meshgrid(*axes, indexing="ij")
    places = torch.stack([x[inside], y[inside]], dim=1)
    reach = 1.0 / (min(extent) / 8.0 if resolution is None else float(resolution))
    pitches = [
        torch.arange(-reach / 2, reach / 2 - 1 / e + 1e-9, 1 / e, dtype=torch.float64)
        for e in extent
    ]
    a, b = torch.meshgrid(*pitches, indexing="ij")
    candidates = torch.stack([a.reshape(-1), b.reshape(-1)], dim=1)
    candidates = candidates[(candidates.abs() > 1e-12).any(dim=1)]
    if not 1 <= int(count) <= len(candidates) + 1:
        raise ValueError(f"the number of spokes lies in [1, {len(candidates) + 1}]")
    where, amounts = _choose_spokes(
        fields[:, inside],
        places,
        torch.full((len(places),), float(flip), dtype=torch.float64),
        candidates,
        int(count),
        regularization,
        0.01,
    )

    # From here in pypulseqpp's units: Hz/m, Hz/m/s and cycles/m.
    top, slew = GAMMA * max_grad, GAMMA * max_slew
    if round(grad_dt / dt) < 1 or abs(round(grad_dt / dt) * dt - grad_dt) > 1e-12:
        raise ValueError("the gradient raster is a whole number of pulse samples")
    # The minimum-time lobe whose flat top covers the slice's k-space width.
    area = time_bandwidth / thickness
    peak = min(top, math.sqrt(slew * area / 2.0))
    flat = grad_dt * math.ceil(area / peak / grad_dt - 1e-9)
    amplitude = area / flat
    rise = math.ceil(max(amplitude / slew, grad_dt) / grad_dt) * grad_dt

    samples = round(flat / dt)
    even = max(8, samples - samples % 2)
    sub = torch.as_tensor(
        _slr.design_slr(even, time_bandwidth, pulse_type="st").real.copy()
    )
    if samples != even:
        sub = _interp(
            sub,
            (torch.arange(even, dtype=torch.float64) + 0.5) / even,
            (torch.arange(samples, dtype=torch.float64) + 0.5) / samples,
        )
    # Hz per radian of spoke weight.
    sub = sub / (2.0 * math.pi * dt * float(sub.sum()))

    moves = torch.cat([where, where.new_zeros((1, 2))]).diff(dim=0)
    z_times, z_levels = [0.0], [0.0]
    blip_corners = [([0.0], [0.0]), ([0.0], [0.0])]
    plateaus = []
    start, sign = 0.0, 1.0
    for j in range(len(where)):
        if start > z_times[-1]:
            z_times.append(start)
            z_levels.append(0.0)
        plateau = start + rise
        plateaus.append(plateau)
        z_times += [plateau, plateau + flat, plateau + flat + rise]
        z_levels += [sign * amplitude, sign * amplitude, 0.0]
        end = plateau + flat + rise
        if j == len(where) - 1:
            start = end
            break
        blips = [
            (
                _shortest_trapezoid(float(moves[j, axis]), top, slew, grad_dt)
                if abs(float(moves[j, axis])) > 1e-9
                else None
            )
            for axis in (0, 1)
        ]
        lengths = [2.0 * blip[1] + blip[2] for blip in blips if blip is not None]
        # Blips play between flat tops; the lobes part only if a blip needs room.
        gap = grad_dt * math.ceil(
            max(0.0, max(lengths, default=0.0) - 2.0 * rise) / grad_dt - 1e-9
        )
        room = 2.0 * rise + gap
        for axis, blip in enumerate(blips):
            if blip is None:
                continue
            height, ramp, top_time = blip
            length = 2.0 * ramp + top_time
            begin = (
                plateau
                + flat
                + grad_dt * math.floor((room - length) / 2 / grad_dt + 1e-9)
            )
            times, levels = blip_corners[axis]
            corners, heights = [begin, begin + ramp], [0.0, height]
            if top_time > 0:
                corners.append(corners[-1] + top_time)
                heights.append(height)
            corners.append(corners[-1] + ramp)
            heights.append(0.0)
            if corners[0] <= times[-1]:
                corners, heights = corners[1:], heights[1:]
            times += corners
            levels += heights
        start = end + gap
        sign = -sign
    total = start

    count_samples = round(total / dt)
    b1 = torch.zeros((fields.shape[0], count_samples), dtype=torch.complex128)
    for j, plateau in enumerate(plateaus):
        first = round(plateau / dt)
        b1[:, first : first + samples] = amounts[:, j, None] * sub[None, :]
    middle = (torch.arange(count_samples, dtype=torch.float64) + 0.5) * dt
    played = torch.zeros((count_samples, 3), dtype=torch.float64)
    corners = []
    for axis, (times, levels) in enumerate([*blip_corners, (z_times, z_levels)]):
        if len(times) > 1 and times[-1] < total:
            times, levels = [*times, total], [*levels, 0.0]
        times = torch.tensor(times, dtype=torch.float64)
        levels = torch.tensor(levels, dtype=torch.float64) / GAMMA
        if len(times) > 1:
            played[:, axis] = _interp(levels, times, middle)
        corners.append((times, levels))
    # What the last lobe winds after its centre, and the way back to k = 0.
    after = sign * (area / 2.0 + 0.5 * amplitude * rise)
    rephase = torch.tensor(
        [float(moves[-1, 0]), float(moves[-1, 1]), -after], dtype=torch.float64
    )
    return Spokes(
        (b1 / GAMMA).to(dtype), played, tuple(corners), where, amounts, rephase / GAMMA
    )


def large_tip(
    target,
    gradient,
    dt: float,
    positions,
    *,
    start=None,
    maps=None,
    off_resonance=None,
    active=None,
    weight=None,
    max_b1: float | None = None,
    power: float = 0.0,
    magnitude_only: bool = False,
    iters: int = 200,
    step: float = 0.01,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A pulse for flips beyond the small-tip range: the simulated
    magnetization is fitted to the wanted one by gradient descent on the
    pulse, from a small-tip design.

    The formulation of AutoDiffPulses (Luo et al., IEEE Trans Med Imaging
    2021, doi:10.1109/TMI.2021.3083104; MIT; ``adpulses/metrics.py``,
    ``penalties.py``, ``optimizers.py``): the
    loss is the squared error between the magnetization the simulator leaves
    and the target, weighted per position (``err_l2``, or with
    ``magnitude_only`` the error of the transverse magnitude,
    ``err_ml2xy``, with the longitudinal error added here so that an
    inversion is a target too), plus a penalty on the pulse's power
    (``pen_l2``).  Taken from mrlang instead: the simulator is
    ``mr.spinors`` with its own gradient, the descent is ``mr.adam``, and a
    peak limit is the projection ``mr.priors.Ball`` after every step, where
    AutoDiffPulses maps the amplitude through a tangent and descends with
    L-BFGS.  The gradient waveform is not changed.

    Parameters
    ----------
    target : tensor ``(points,)``, real or complex
        The flip wanted at each position, in radians, with the phase of the
        pulse that would make it, as in :func:`small_tip`: the magnetization
        fitted is ``Mxy = -i sin|t| exp(i arg t)``, ``Mz = cos|t|``.
    gradient, dt, positions, maps, off_resonance, active, weight
        As in :func:`small_tip`.
    start : tensor, optional
        The pulse to start from, ``(samples,)`` or ``(channels, samples)``
        in tesla: by default the small-tip design for the target, which is
        the usual start and decides which nearby optimum is found.
    max_b1 : float, optional
        Peak of each channel's waveform, in tesla.
    power : float
        Weight of the pulse's power, as ``regularization`` in
        :func:`small_tip`: the squared flip per sample, summed, against the
        squared error of the magnetization, summed.
    magnitude_only : bool
        Leave the phase of the transverse magnetization free.
    iters, step
        Steps of Adam, and the size of one as a fraction of the start's peak.

    Returns
    -------
    tensor ``(samples,)``, or ``(channels, samples)`` with ``maps``, in tesla:
    the best pulse seen, never worse by the loss than the start.
    """
    from ._adam import adam
    from ._pulse import spinors
    from .design import GAMMA
    from .priors import Ball

    wave = torch.as_tensor(gradient, dtype=torch.float64)
    places = torch.as_tensor(positions, dtype=torch.float64)
    wanted = torch.as_tensor(target).to(torch.complex128)
    points = places.shape[0]
    if wanted.shape != (points,):
        raise ValueError("the target has one value per position")
    fields = None if maps is None else torch.as_tensor(maps).to(torch.complex128)
    detuning = None
    if off_resonance is not None:
        detuning = torch.as_tensor(off_resonance, dtype=torch.float64)
    samples = wave.shape[0]
    on = torch.ones(samples, dtype=torch.bool)
    if active is not None:
        on = torch.as_tensor(active, dtype=torch.bool)
    if start is None:
        first = small_tip(
            wanted,
            wave,
            dt,
            places,
            maps=fields,
            off_resonance=detuning,
            active=active,
            weight=weight,
            regularization=power,
        )
    else:
        first = torch.as_tensor(start).to(torch.complex128)
    single = first.ndim == 1
    first = first[None] if single else first
    channels = 1 if fields is None else fields.shape[0]
    if first.shape != (channels, samples):
        raise ValueError(f"the start is a pulse of shape ({channels}, {samples})")
    peak = float(first.abs().amax())
    if not peak > 0:
        raise ValueError("the start is a pulse that is zero")
    if max_b1 is not None and not max_b1 > 0:
        raise ValueError("max_b1 is positive")
    if power < 0 or iters < 1 or not 0 < step < 1:
        raise ValueError("power is not negative, iters at least 1, step in (0, 1)")
    counts = None
    if weight is not None:
        counts = torch.as_tensor(weight, dtype=torch.float64)
        if counts.shape != (points,) or bool((counts < 0).any()):
            raise ValueError("weight has one value per position, none negative")

    angle = wanted.abs()
    across = -1j * torch.sin(angle) * torch.exp(1j * torch.angle(wanted))
    along = torch.cos(angle)
    unit = 2.0 * math.pi * GAMMA * dt
    if fields is None:
        fields = torch.ones((1, points), dtype=torch.complex128)

    def loss(b1):
        played = torch.where(on, b1, torch.zeros_like(b1))
        a, b = spinors(
            played,
            dt,
            gradient=wave,
            positions=places,
            off_resonance=detuning,
            maps=fields,
        )
        mxy = -2.0 * (a * b).conj()
        mz = a.abs() ** 2 - b.abs() ** 2
        if magnitude_only:
            error = (mxy.abs() - across.abs()) ** 2 + (mz - along) ** 2
        else:
            error = (mxy - across).abs() ** 2 + (mz - along) ** 2
        if counts is not None:
            error = error * counts
        return error.sum() + power * (unit * played).abs().pow(2).sum()

    best = {"value": math.inf, "pulse": first}

    def keep_best(_, b1, value):
        if float(value) < best["value"]:
            best["value"], best["pulse"] = float(value), b1.detach().clone()

    limit = None if max_b1 is None else Ball(float(max_b1))
    if limit is not None:
        first = limit.prox(first, 1.0)
    last = adam(
        loss, first, iters=iters, step=step * peak, prior=limit, monitor=keep_best
    )
    with torch.no_grad():
        if float(loss(last)) < best["value"]:
            best["pulse"] = last
    out = torch.where(on, best["pulse"], torch.zeros_like(best["pulse"])).to(dtype)
    return out[0] if single else out
