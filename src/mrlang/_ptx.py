"""Pulses designed against maps: small-tip pulses on any gradient, for one
transmit channel or several, and static shims.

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

A static shim has one unknown per channel, so its least squares is a small
dense system solved directly (``torch.linalg``), as in pypulseqpp.
"""

from __future__ import annotations

import math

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
