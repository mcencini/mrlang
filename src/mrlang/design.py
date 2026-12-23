"""Gradient waveform design: the fastest waveform along a k-space path, and
what a scanner limits about a waveform, as functions one can differentiate.

    import mrlang as mr

    # k: (n, 2) or (n, 3) samples of a path, in cycles per metre
    g = mr.design.traj_to_grad(
        k, max_grad=40e-3, max_slew=150.0, dt=10e-6,
        pns_model=model, forbidden_bands=[mr.design.Band(540, 640)],
    )                                      # (samples, 3), tesla per metre

    r = mr.design.pns(g, model, dt=10e-6)  # nerve response per axis
    r.norm(dim=-1).max().backward()        # and its gradient by the waveform

    g = mr.design.refine(k, g, max_grad=40e-3, max_slew=150.0, dt=10e-6,
                         pns_model=model, forbidden_bands=bands)   # shorter

Everything is in SI units: gradients in tesla per metre, slew in tesla per
metre per second, time in seconds, k-space in cycles per metre.  A waveform is
a tensor ``(..., samples, 3)``, the last axis being the scanner's x, y, z.

The sweep along a path, the nerve models and the reading of forbidden bands
are those of pypulseqpp (``traj_to_grad``, ``safety.check_pns``,
``safety.check_mech_resonance``), copied into ``runtime/design``; the sweep
itself is MRArbGrad's.  They give the same waveform, sample for sample.
``refine`` shortens that waveform by gradient descent on its timing, after
OPTIKS.  ``align_adc`` lays a readout's ADC window on the section of the path
it is to sample, as pypulseqpp's readouts do.  ``lobe`` is the shortest lobe
with given moments under the same limits, the problem GrOpt solves.

For pulses, ``rf_power`` gives energy, peak power and RMS amplitude, and
``sar`` the local and global SAR of a pulse from virtual observation points,
as pypulseqpp's ``calc_rf_power`` and ``safety.check_sar`` compute them for
one pulse; both can be differentiated by the pulse's samples.

**What a model can promise.**  The nerve models and the band reading predict
what a scanner will measure; they do not replace it.  A waveform that passes
here can still be refused by the scanner's own stimulation monitor or
resonance check, which use the vendor's coefficients for the installed
gradient coil.  The scanner's checks are the authority.
"""

from __future__ import annotations

import ctypes
import math
import warnings
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import torch

from ._diffusion import DiffusionEncoding, b_value, diffusion_encoding
from ._ptx import Spokes, large_tip, rf_shim, small_tip, spokes
from ._runtime import design_library
from ._scores import contrast_score, signal_score, train_duration
from ._train_design import (
    PD_CENTRE,
    PD_PERIPHERY,
    FittedBusse,
    busse_train,
    fit_busse,
    pd_target,
    pd_train,
    psf_forms,
)
from ._tune import Tuned, tune

__all__ = [
    "GAMMA",
    "Band",
    "BandReading",
    "ChronaxieModel",
    "EventMoments",
    "Readout",
    "Refined",
    "RfPower",
    "SafeModel",
    "Sar",
    "VopModel",
    "adc_dwell",
    "align_adc",
    "event_moments",
    "lobe",
    "lobes",
    "Part",
    "eddy_residual",
    "diffusion_encoding",
    "DiffusionEncoding",
    "b_value",
    "moments",
    "pns",
    "read_bands",
    "refine",
    "rf_power",
    "sar",
    "slew",
    "slr",
    "spectrum",
    "traj_to_grad",
    "verse",
    "min_time_verse",
    "Verse",
    "gslider",
    "hadamard",
    "recursive_slr",
    "multiband",
    "band_phases",
    "adiabatic",
    "half_passages",
    "b1_selective",
    "b1_gslider",
    "b1_hadamard",
    "bloch_siegert",
    "tune",
    "signal_score",
    "contrast_score",
    "train_duration",
    "busse_train",
    "pd_train",
    "pd_target",
    "psf_forms",
    "fit_busse",
    "FittedBusse",
    "PD_CENTRE",
    "PD_PERIPHERY",
    "Tuned",
    "spectral_spatial",
    "SpectralSpatial",
    "selective_2d",
    "small_tip",
    "rf_shim",
    "large_tip",
    "spokes",
    "Spokes",
]

#: Gyromagnetic ratio of hydrogen, in Hz per tesla.
GAMMA = 42.576e6

_SAFE_FIELDS = ("a1", "a2", "a3", "tau1", "tau2", "tau3", "stim_limit", "g_scale")


class SafeModel(NamedTuple):
    """SAFE nerve model (Hebrank and Gebhardt, ISMRM 2000): per axis, three
    low-pass filters of the slew, the second of its magnitude.

    Each axis is ``(a1, a2, a3, tau1, tau2, tau3, stim_limit, g_scale)``: the
    weights of the three filters (they sum to one), their time constants in
    milliseconds, the stimulation limit in T/m/s and the axis's gradient
    scale.  These are the numbers of a Siemens ``.asc`` gradient description.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    z: tuple[float, ...]

    @classmethod
    def from_hardware(cls, hardware) -> SafeModel:
        """From a description shaped like PyPulseq's ``safe_example_hw()``:
        attributes ``x``, ``y``, ``z``, each with ``a1``..``a3``,
        ``tau1``..``tau3``, ``stim_limit`` and ``g_scale``."""
        return cls(
            *(
                tuple(float(getattr(getattr(hardware, axis), f)) for f in _SAFE_FIELDS)
                for axis in "xyz"
            )
        )


class ChronaxieModel(NamedTuple):
    """Rheobase-chronaxie nerve model (IEC 60601-2-33): the slew convolved
    with ``c / (c + t)^2``, as a fraction of ``rheobase / alpha``.

    ``chronaxie`` in seconds; ``rheobase`` in T/m/s and ``alpha`` as one
    value or one per axis.
    """

    chronaxie: float
    rheobase: float | tuple[float, float, float]
    alpha: float | tuple[float, float, float] = 1.0


class Band(NamedTuple):
    """A mechanical resonance of the gradient coil: frequencies in Hz the
    waveform must not drive.  With a positive ``tolerance`` (T/m) the band
    only applies where the gradient is above it."""

    f_min: float
    f_max: float
    tolerance: float = 0.0


class Part(NamedTuple):
    """Moments over part of a lobe, for :func:`lobe`: of its samples from
    ``start`` to ``end``, in seconds on the lobe's time axis (from its start;
    with ``origin="end"`` from its end, and then negative)."""

    start: float
    end: float
    #: (M0, M1, M2) of that part, as for the lobe; ``None`` for one left free.
    moments: tuple
    #: Where time is zero for them, on the same axis.  Left out: as the lobe's.
    zero: float = 0.0


class BandReading(NamedTuple):
    """What :func:`read_bands` found."""

    #: Per band, the windows in which any axis exceeds it.
    failing: torch.Tensor
    #: Per band and axis, the strongest amplitude read inside it (T/m) ...
    peak: torch.Tensor
    #: ... and the frequency it was read at (Hz).
    frequency: torch.Tensor
    #: How many windows were read.
    windows: int


def _per_axis(value, what: str) -> tuple[float, float, float]:
    values = (value,) * 3 if isinstance(value, int | float) else tuple(value)
    if len(values) != 3:
        raise ValueError(f"{what} is one value or one per axis")
    return tuple(float(v) for v in values)


def _coefficients(model) -> tuple[int, ctypes.Array]:
    """The model as the library reads it: its kind and its coefficients."""
    if isinstance(model, ChronaxieModel):
        c = (
            float(model.chronaxie),
            *_per_axis(model.rheobase, "rheobase"),
            *_per_axis(model.alpha, "alpha"),
        )
        if min(c) <= 0.0:
            raise ValueError("chronaxie, rheobase and alpha must be positive")
        return 1, (ctypes.c_double * 7)(*c)
    if not isinstance(model, SafeModel):
        if all(hasattr(model, axis) for axis in "xyz"):
            model = SafeModel.from_hardware(model)
        else:
            raise TypeError(
                "a nerve model is a SafeModel, a ChronaxieModel, or a SAFE "
                "description shaped like PyPulseq's safe_example_hw()"
            )
    flat = []
    for name, axis in zip("xyz", model, strict=True):
        values = tuple(float(v) for v in axis)
        if len(values) != 8:
            raise ValueError(f"SAFE axis {name} takes {', '.join(_SAFE_FIELDS)}")
        if abs(sum(values[:3]) - 1.0) > 1e-3:
            raise ValueError(f"SAFE axis {name}: a1 + a2 + a3 must be 1")
        if min(values[3:7]) <= 0.0:
            raise ValueError(
                f"SAFE axis {name}: time constants and stim_limit must be positive"
            )
        flat += values
    return 0, (ctypes.c_double * 24)(*flat)


def _library() -> ctypes.CDLL:
    lib = design_library()
    if lib is None:
        raise RuntimeError(
            "the gradient design module is not built for this machine; "
            "run tools/build_modules.py"
        )
    return lib


def _check(error: bytes | None) -> None:
    if error is not None:
        raise ValueError(error.decode())


def _host(g: torch.Tensor) -> torch.Tensor:
    """A waveform as the library reads it: on the host, contiguous doubles."""
    return g.detach().to("cpu", torch.float64).contiguous()


def _waveform(g, what: str = "a waveform") -> torch.Tensor:
    g = torch.as_tensor(g)
    if g.ndim < 2 or g.shape[-1] != 3 or g.is_complex():
        raise ValueError(
            f"{what} is real, (..., samples, 3); this one is {tuple(g.shape)}"
        )
    return g if g.is_floating_point() else g.to(torch.get_default_dtype())


def _nerve(kind, coefficients, g, weight, dt) -> torch.Tensor:
    """The nerve response of waveforms (count, n, 3), or with ``weight`` the
    adjoint of the response at them."""
    out = torch.empty_like(g)
    lib = _library()
    args = (
        kind,
        coefficients,
        g.data_ptr(),
        *(() if weight is None else (weight.data_ptr(),)),
        g.shape[0],
        g.shape[1],
        dt,
        out.data_ptr(),
    )
    fn = (
        lib.mrlang_cpu_design_pns
        if weight is None
        else lib.mrlang_cpu_design_pns_adjoint
    )
    _check(fn(*args))
    return out


class _Pns(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, kind, coefficients, dt):
        host = _host(g).reshape(-1, g.shape[-2], 3)
        ctx.save_for_backward(g)
        ctx.model = kind, coefficients, dt
        return _nerve(kind, coefficients, host, None, dt).reshape(g.shape).to(g)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, weight):
        (g,) = ctx.saved_tensors
        kind, coefficients, dt = ctx.model
        shape = (-1, g.shape[-2], 3)
        pulled = _nerve(
            kind,
            coefficients,
            _host(g).reshape(shape),
            _host(weight).reshape(shape),
            dt,
        )
        return pulled.reshape(g.shape).to(g), None, None, None


def pns(g, model, dt: float) -> torch.Tensor:
    """Peripheral nerve response to a gradient waveform played from rest.

    Parameters
    ----------
    g : tensor ``(..., samples, 3)``
        Gradient on the physical axes, in T/m.
    model : SafeModel or ChronaxieModel
        Or a SAFE description shaped like PyPulseq's ``safe_example_hw()``.
    dt : float
        Raster of ``g``, in seconds.

    Returns
    -------
    tensor like ``g``
        The response of each axis at each sample, as a fraction of the model's
        threshold (1 is the limit).  The scanner compares the combination of
        the axes, ``pns(...).norm(dim=-1)``.

    Gradients by ``g`` cost one pass backwards over the waveform.  They are
    exact away from the kinks of the model (a filter state crossing zero) and
    one-sided at them; a gradient of a gradient is not available.

    A model predicts; the scanner's own stimulation monitor decides.
    """
    g = _waveform(g)
    kind, coefficients = _coefficients(model)
    if not dt > 0.0:
        raise ValueError("the raster must be positive")
    return _Pns.apply(g, kind, coefficients, float(dt))


def slew(g, dt: float) -> torch.Tensor:
    """Slew of a waveform played from rest, in T/m/s: sample ``i`` is the step
    from sample ``i - 1`` over one raster, the first from zero.  This is the
    slew the nerve models read."""
    g = _waveform(g)
    return torch.diff(g, dim=-2, prepend=torch.zeros_like(g[..., :1, :])) / dt


def moments(g, dt: float, orders: Sequence[int] = (0, 1, 2)) -> torch.Tensor:
    """Gradient moments ``\\int g(t) t^k dt`` of a waveform, ``(..., orders, 3)``
    in T/m s^(k+1), time counted from the waveform's start with each sample
    at the centre of its raster interval.

    The zeroth moment times ``GAMMA`` is the k-space step in cycles per metre;
    a waveform with zero first moment leaves no phase on spins moving at
    constant velocity, and with zero second moment none on constant
    acceleration.
    """
    g = _waveform(g)
    t = (torch.arange(g.shape[-2], dtype=g.dtype, device=g.device) + 0.5) * dt
    powers = torch.stack([t**k for k in orders])  # (orders, samples)
    return torch.einsum("kn,...na->...ka", powers, g) * dt


class EventMoments(NamedTuple):
    """What a simulation needs of one gradient event: see :func:`event_moments`."""

    #: ``(..., 2, 3)``: the zeroth moment (rad/m) and the first (rad s/m).
    moments: torch.Tensor
    #: ``(..., 3)``: the integral of k(t) over the event, in rad s/m.
    k_integral: torch.Tensor
    #: ``(..., 3, 3)``: the integral of k(t) k(t)^T, in rad^2 s/m^2.
    b_integral: torch.Tensor
    #: Seconds.
    duration: float


def event_moments(g, dt: float, gamma: float = GAMMA) -> EventMoments:
    """A gradient event as a signal simulation reads it.

    ``k(t)`` is the phase per metre the event has wound up by time ``t`` from
    its start, ``2 pi gamma`` times the running integral of ``g``.  The zeroth
    moment is ``k`` at the end: the dephasing the event leaves.  The first
    moment, timed from the event's start, is the phase per unit velocity.  The
    two integrals of ``k`` give diffusion: a state that enters with ``k0`` is
    damped by ``exp(-D (|k0|^2 T + 2 k0 . k_integral + trace(b_integral)))``,
    so for an event entered at rest ``trace(b_integral)`` is its b-value.

    The gradient is constant over each raster interval, so every integral is
    exact; all of them can be differentiated by ``g``.
    """
    g = _waveform(g)
    scale = 2.0 * math.pi * gamma
    step = g * (scale * dt)  # what each sample adds to k
    after = torch.cumsum(step, dim=-2)
    before = after - step
    # k is linear over an interval, from `before` to `after`.
    k_integral = (0.5 * dt) * (before + after).sum(dim=-2)
    outer = lambda a, b: torch.einsum("...ni,...nj->...ij", a, b)  # noqa: E731
    b_integral = (dt / 3.0) * (outer(before, before) + outer(after, after)) + (
        dt / 6.0
    ) * (outer(before, after) + outer(after, before))
    return EventMoments(
        moments(g, dt, (0, 1)) * scale, k_integral, b_integral, g.shape[-2] * dt
    )


def _windows(samples: int, width: int, step: int) -> int:
    return 1 if samples <= width else (samples - width + step - 1) // step + 1


def spectrum(
    g,
    dt: float,
    *,
    window: float = 20e-3,
    stride: float | None = None,
    oversampling: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Amplitude spectrum of a waveform, a window at a time, as a scanner's
    resonance check reads it.

    Windows of ``window`` seconds start every ``stride`` (half a window by
    default), the last where it covers the end, zero-filled.  Each is
    mean-subtracted, Hann-tapered and transformed at ``oversampling`` times its
    length; an amplitude is ``2 |X_k| / sum(w)``, so a sustained sinusoid of
    amplitude A at a bin reads A.

    Returns
    -------
    frequency : tensor ``(bins,)``, in Hz
    amplitude : tensor ``(..., windows, bins, 3)``, in the unit of ``g``

    Written in PyTorch operations, so it can be differentiated, and run on any
    device.  :func:`read_bands` judges the same reading against bands.
    """
    g = _waveform(g)
    width = max(1, round(window / dt))
    step = max(1, round((0.5 * window if stride is None else stride) / dt))
    count = _windows(g.shape[-2], width, step)
    padded = (count - 1) * step + width
    x = torch.nn.functional.pad(g, (0, 0, 0, max(0, padded - g.shape[-2])))
    frames = x.unfold(-2, width, step)  # (..., windows, 3, width)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    taper = 0.5 * (
        1.0
        - torch.cos(
            2.0 * math.pi * torch.arange(width, dtype=g.dtype, device=g.device) / width
        )
    )
    length = width * max(1, oversampling)
    lines = torch.fft.rfft(frames * taper, n=length, dim=-1)
    amplitude = lines.abs() * (2.0 / taper.sum())
    frequency = torch.arange(length // 2 + 1, dtype=g.dtype, device=g.device) / (
        length * dt
    )
    return frequency, amplitude.transpose(-1, -2)


def read_bands(
    g,
    dt: float,
    bands: Iterable[Band],
    *,
    window: float = 20e-3,
    stride: float | None = None,
    floor: float = 8e-3,
    line: float = 6e-3,
    oversampling: int = 3,
    reread: int = 4,
    reread_keep: float = 0.8,
) -> BandReading:
    """Read one waveform ``(samples, 3)`` against forbidden bands, as
    pypulseqpp's ``check_mech_resonance`` reads a sequence.

    A window fails a band when its spectrum (see :func:`spectrum`) inside the
    band exceeds ``floor`` (T/m), or, for a band with a tolerance, exceeds
    ``line`` while the axis's gradient in the window is above the tolerance.
    A failing window is read again over a window ``reread`` times as long:
    when the strongest line there lies outside the band and keeps
    ``reread_keep`` of the short reading, it is a neighbouring line leaking
    in, and does not count.

    The thresholds are pypulseqpp's defaults.  The scanner's own resonance
    check is the authority.
    """
    g = _waveform(g)
    if g.ndim != 2:
        raise ValueError(f"one waveform (samples, 3) is read; got {tuple(g.shape)}")
    bands = [Band(*band) for band in bands]
    host = _host(g)
    rows = (ctypes.c_double * (4 * len(bands)))()
    for b, band in enumerate(bands):
        tolerant = band.tolerance > 0.0
        rows[4 * b : 4 * b + 4] = (
            band.f_min,
            band.f_max,
            line if tolerant else floor,
            band.tolerance if tolerant else 0.0,
        )
    options = (ctypes.c_double * 5)(
        window,
        0.5 * window if stride is None else stride,
        oversampling,
        reread,
        reread_keep,
    )
    failing = torch.zeros(len(bands), dtype=torch.int64)
    peaks = torch.zeros(len(bands), 3, 2, dtype=torch.float64)
    windows = ctypes.c_int64()
    _check(
        _library().mrlang_cpu_design_bands(
            host.data_ptr(),
            host.shape[0],
            dt,
            rows,
            len(bands),
            options,
            failing.data_ptr(),
            peaks.data_ptr(),
            ctypes.byref(windows),
        )
    )
    return BandReading(failing, peaks[..., 0], peaks[..., 1], windows.value)


#: Fraction of the slew limit the sweep is held under: its waveforms pass the
#: limit they are given by up to 0.03 % (pypulseqpp, _traj_to_grad.py).
_SLEW_MARGIN = 1e-3


def traj_to_grad(
    k,
    *,
    max_grad: float,
    max_slew: float,
    dt: float = 10e-6,
    pns_model=None,
    pns_limit: float = 0.9,
    forbidden_bands: Iterable[Band] = (),
    gamma: float = GAMMA,
    oversampling: int = 8,
    start_at_zero: bool = True,
    end_at_zero: bool = True,
    spectrum_window: float = 20e-3,
    spectrum_floor: float = 8e-3,
    spectrum_line: float = 6e-3,
    rounds: int = 8,
    band_rounds: int = 12,
    return_sweeps: bool = False,
) -> torch.Tensor:
    """The fastest gradient waveform that traces a k-space path.

    The samples of ``k`` say where the readout goes, not how fast: the path is
    the cubic spline through them, and the waveform is found by a sweep along
    it, backwards and then forwards, under the limits on the size of the
    gradient vector and of its slew (MRArbGrad).  The number of samples that
    comes back is therefore not the number that went in.

    With ``pns_model`` the slew limit is lowered, along the stretch before
    every sample whose nerve response passes ``pns_limit``, and the sweep is
    repeated.  With ``forbidden_bands`` the amplitude limit is lowered where
    the gradient vector turns at a frequency inside a band the waveform's
    spectrum fails, and the sweep is repeated.  Both are pypulseqpp's rules
    and stop after a bounded number of sweeps: check what comes back with
    :func:`pns` and :func:`read_bands`.

    Parameters
    ----------
    k : tensor ``(points, 2)`` or ``(points, 3)``
        Samples of the path, in cycles per metre.
    max_grad, max_slew : float
        Limits on the gradient vector's norm (T/m) and on its slew (T/m/s).
        ``max_grad`` may also be a tensor ``(points,)``: a limit at each
        sample of the path, linear between samples (not in pypulseqpp).  The
        sample spacing of a readout and the peak B1 of a VERSE pulse are such
        limits.
    dt : float
        Gradient raster, in seconds.
    pns_model : SafeModel or ChronaxieModel, optional
    pns_limit : float
        Fraction of the model's threshold the response is held under.  The
        default leaves a tenth for what the rest of the sequence adds
        (pypulseqpp's ``MAX_PNS_DERATE``).
    forbidden_bands : iterable of Band
    gamma : float
        Hz per tesla.
    oversampling : int
        Steps of the sweep per raster interval.
    start_at_zero, end_at_zero : bool
        Ramp up from and back down to rest; otherwise start or end at
        ``max_grad``.
    spectrum_window, spectrum_floor, spectrum_line
        How the bands are read: see :func:`read_bands`.
    rounds, band_rounds : int
        Sweeps per reading of the spectrum, and readings.
    return_sweeps : bool
        Also return how many sweeps were run.

    Returns
    -------
    tensor ``(samples, 3)``, in T/m, with the dtype and device of ``k``.

    The result is not differentiable by ``k``.  It is the same waveform, sample
    for sample, as ``pypulseqpp.traj_to_grad`` returns for these settings.
    """
    k = torch.as_tensor(k)
    if not k.is_floating_point():
        k = k.to(torch.get_default_dtype())
    if k.ndim != 2 or k.shape[-1] not in (2, 3):
        raise ValueError(
            f"a path is (points, 2) or (points, 3); this one is {tuple(k.shape)}"
        )
    if oversampling < 2:
        raise ValueError("oversampling must be at least 2")
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    path = torch.zeros(k.shape[0], 3, dtype=torch.float64)
    path[:, : k.shape[1]] = k.detach()
    bands = [Band(*band) for band in forbidden_bands]
    kind, coefficients = (-1, None) if pns_model is None else _coefficients(pns_model)
    rows = (ctypes.c_double * (3 * len(bands)))()
    for b, band in enumerate(bands):
        rows[3 * b : 3 * b + 3] = (band.f_min, band.f_max, band.tolerance * gamma)
    # In the order of `Setting` in runtime/cpu/design.cpp; gradients in the
    # path's unit per second (Hz/m).
    cap, highest = None, max_grad
    if isinstance(max_grad, torch.Tensor) and max_grad.ndim > 0:
        if max_grad.shape != k.shape[:1]:
            raise ValueError(
                "a gradient limit along the path has one value per sample of it"
            )
        cap = (max_grad.detach().to(torch.float64) * gamma).contiguous()
        highest = float(max_grad.max())
    settings = (ctypes.c_double * 18)(
        max_slew * gamma * (1.0 - _SLEW_MARGIN),
        float(highest) * gamma,
        dt,
        oversampling,
        start_at_zero,
        end_at_zero,
        pns_limit,
        gamma,
        spectrum_window,
        spectrum_floor * gamma,
        spectrum_line * gamma,
        50.0,  # Hz a failing band is first widened by, on each side
        25.0,  # and by which it is widened again at each reading
        band_rounds,
        0.25,  # the slew limit is never lowered below this fraction of it
        0.2e-3,  # seconds a lowered slew limit is eased over
        2e-3,  # seconds a band's amplitude cap is eased over
        rounds,
    )
    lib = _library()
    result, samples, sweeps = ctypes.c_void_p(), ctypes.c_int64(), ctypes.c_int()
    _check(
        lib.mrlang_cpu_design_sweep(
            path.data_ptr(),
            path.shape[0],
            None if cap is None else cap.data_ptr(),
            settings,
            kind,
            coefficients,
            rows,
            len(bands),
            ctypes.byref(result),
            ctypes.byref(samples),
            ctypes.byref(sweeps),
        )
    )
    g = torch.empty(samples.value, 3, dtype=torch.float64)
    lib.mrlang_cpu_design_take(result, g.data_ptr())
    g = (g / gamma).to(k)
    return (g, sweeps.value) if return_sweeps else g


def _interp(y: torch.Tensor, x: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """``y(x)`` at ``at``, linear between the samples and held past them; it
    can be differentiated by ``y``, ``x`` and ``at`` (OPTIKS, ``tensorInterp``)."""
    i = torch.searchsorted(x.detach(), at.detach(), right=True).clamp(1, len(x) - 1)
    weight = ((at - x[i - 1]) / (x[i] - x[i - 1])).clamp(0.0, 1.0)
    if y.ndim > 1:
        weight = weight[:, None]
    return y[i - 1] * (1.0 - weight) + y[i] * weight


def _barrier(x: torch.Tensor, delta: float) -> torch.Tensor:
    """OPTIKS's leaky log barrier of ``x <= 1``: ``-log(1 - x)`` up to
    ``1 - delta``, and from there the straight line that continues it, so that
    a step past the limit is costly but not infinite."""
    inside = x < 1.0 - delta
    room = torch.where(inside, 1.0 - x, torch.full_like(x, delta))
    return torch.where(
        inside, -torch.log(room), (x - 1.0) / delta + 1.0 - math.log(delta)
    )


def _curve(path: torch.Tensor, at: torch.Tensor | None):
    """The curve the sweep follows through a path (points, 3): its length as
    the sweep counts it, and with ``at`` its position and first and second
    derivative there."""
    lib = _library()
    length = ctypes.c_double()
    count = 0 if at is None else len(at)
    out = [torch.empty(count, 3, dtype=torch.float64) for _ in range(3)]
    _check(
        lib.mrlang_cpu_design_curve(
            path.data_ptr(),
            path.shape[0],
            None if at is None else at.data_ptr(),
            count,
            *(o.data_ptr() if count else None for o in out),
            ctypes.byref(length),
        )
    )
    return (length.value, *out)


def _turns(model) -> int:
    """In how many ways the readout axes are laid on the scanner's to read a
    nerve response: one where the model's axes are alike, else the three
    cyclic ones, as in the sweep."""
    if isinstance(model, ChronaxieModel):
        rheobase = _per_axis(model.rheobase, "rheobase")
        alpha = _per_axis(model.alpha, "alpha")
        if len(set(rheobase)) == 1 and len(set(alpha)) == 1:
            return 1
    return 3


class Refined(NamedTuple):
    """What :func:`refine` returns with ``return_info``."""

    #: The waveform, ``(samples, 3)`` in T/m.
    gradient: torch.Tensor
    #: Whether it is shorter than the waveform that was given.
    improved: bool
    #: Durations of the given waveform and of this one, in seconds.
    before: float
    after: float
    #: Steps of the descent that were run.
    steps: int


def refine(
    k,
    g,
    *,
    max_grad: float,
    max_slew: float,
    dt: float = 10e-6,
    pns_model=None,
    pns_limit: float = 0.9,
    forbidden_bands: Iterable[Band] = (),
    gamma: float = GAMMA,
    steps: int = 1000,
    learning_rate: float = 0.03,
    time_weight: float = 30.0,
    points: int | None = None,
    spectrum_window: float = 20e-3,
    spectrum_floor: float = 8e-3,
    spectrum_line: float = 6e-3,
    return_info: bool = False,
):
    """Shorten a waveform along its path by gradient descent on its timing.

    :func:`traj_to_grad` holds a nerve model and forbidden bands by rules:
    lower the slew before a response over the limit, cap the amplitude where
    the gradient turns at a forbidden frequency.  The rules are fast and
    cautious.  This starts from their waveform and moves the speed along the
    path, everywhere at once, down the gradient of the duration, with the
    limits as barriers: the measures of this module are what it
    differentiates.  The path is not changed, only how fast each part of it
    is played.

    The formulation is OPTIKS's (McCready et al., IEEE TMI 2025): the unknown
    is the speed along the path at a set of arc lengths, kept under what the
    gradient limit and the path's curvature allow by a sigmoid; time is the
    integral of one over the speed; the waveform is the path read at the
    raster's times.  It differs in where it starts (the rules' waveform), in
    where the unknowns are (where that waveform is at every half raster, not
    evenly along the path), in what it keeps (the shortest waveform met that
    passes every check, not the lowest loss), and in the nerve and band
    measures, which are this module's.

    Parameters
    ----------
    k : tensor ``(points, 2)`` or ``(points, 3)``
        The path given to :func:`traj_to_grad`, in cycles per metre.
    g : tensor ``(samples, 3)``
        The waveform to start from, in T/m: the result of :func:`traj_to_grad`
        for the same limits.
    max_grad, max_slew, dt, pns_model, pns_limit, forbidden_bands, gamma
        As for :func:`traj_to_grad`.  The nerve response is held under
        ``pns_limit`` for the three ways the readout axes can lie on the
        scanner's, as there.
    steps : int
        Steps of the descent.  A spiral under a nerve model settles within
        about 1000; a path held out of bands can still gain after 3000.
    learning_rate, time_weight : float
        Step of the descent (Adam) and the weight of the duration against the
        barriers.
    points : int, optional
        Place this many unknowns evenly along the path, as OPTIKS does,
        instead of where the given waveform is at every half raster.
    spectrum_window, spectrum_floor, spectrum_line
        How the bands are read: see :func:`read_bands`.  A band counts as
        passed only if no window reads above its threshold, which is stricter
        than :func:`read_bands` (no second reading, no tolerance).
    return_info : bool
        Return a :class:`Refined` instead of the waveform alone.

    Returns
    -------
    tensor ``(samples, 3)``, in T/m, like ``g``: the shortest waveform met
    that holds every limit, or ``g`` itself when none shorter was found.  The
    result is never longer than ``g``.

    The checks it passes are this module's models.  The scanner's own
    stimulation and resonance checks decide.
    """
    k = torch.as_tensor(k)
    given = _waveform(g)
    if k.ndim != 2 or k.shape[-1] not in (2, 3) or given.ndim != 2:
        raise ValueError("a path is (points, 2 or 3) and its waveform (samples, 3)")
    path = torch.zeros(k.shape[0], 3, dtype=torch.float64)
    path[:, : k.shape[1]] = k.detach()
    start = _host(given)
    bands = [Band(*band) for band in forbidden_bands]
    slew_limit = max_slew * (1.0 - _SLEW_MARGIN)

    # The curve, as the sweep reads it, at 20 places per sample of the path:
    # between them it is taken as straight.
    span, *_ = _curve(path, None)
    places = torch.linspace(0.0, span, 20 * len(path), dtype=torch.float64)
    _, dense, _, _ = _curve(path, places)
    arc = torch.cat(
        [
            torch.zeros(1, dtype=torch.float64),
            (dense[1:] - dense[:-1]).norm(dim=-1).cumsum(0),
        ]
    )
    length = float(arc[-1])
    speed = gamma * start.norm(dim=-1)
    if points:
        s = torch.linspace(0.0, length, points, dtype=torch.float64)
    else:
        # Where the given waveform is at every half raster: close together
        # where it is slow, which is where the timing has most to decide.
        steps_taken = (speed * dt).clamp_min(1e-9 * length)
        edges = torch.cat([torch.zeros(1, dtype=torch.float64), steps_taken.cumsum(0)])
        edges = edges * (length / edges[-1])
        halves = torch.linspace(
            0.0, len(start), 2 * len(start) + 1, dtype=torch.float64
        )
        s = _interp(edges, torch.arange(len(start) + 1, dtype=torch.float64), halves)
    ds = torch.diff(s)
    _, _, first, second = _curve(path, _interp(places, arc, s))
    bend = torch.linalg.cross(first, second).norm(dim=-1) / first.norm(dim=-1) ** 3
    # The fastest the path may be played at each place: the gradient limit,
    # and the slew a bend needs at that speed.
    fastest = torch.minimum(
        torch.full_like(s, gamma * max_grad),
        torch.sqrt(gamma * slew_limit / bend.clamp_min(1e-12)),
    )

    # The speed of the given waveform along the path, as the unknown's start.
    reached = torch.cumsum(speed, 0) * dt
    slowest = 0.5 * gamma * slew_limit * dt  # half a first step from rest
    begin = _interp(speed, reached - 0.5 * speed * dt, s)
    begin = torch.minimum(begin.clamp_min(slowest), 0.999 * fastest) / fastest
    unknown = torch.log(begin / (1.0 - begin)).requires_grad_()

    samples = int(1.15 * len(start)) + 2
    times = torch.arange(samples + 1, dtype=torch.float64) * dt
    model = None if pns_model is None else _coefficients(pns_model)
    turns = _turns(pns_model)

    def played(unknown):
        """The waveform on the raster for a speed along the path, and its duration."""
        v = fastest * torch.sigmoid(unknown)
        arrival = torch.cat(
            [
                torch.zeros(1, dtype=torch.float64),
                (0.5 * (1.0 / v[1:] + 1.0 / v[:-1]) * ds).cumsum(0),
            ]
        )
        duration = arrival[-1]
        place = _interp(s, arrival, times)
        place = torch.where(times < duration, place, torch.full_like(place, length))
        return torch.diff(_interp(dense, arc, place), dim=0) / (gamma * dt), duration

    def measured(waveform):
        """Each limited measure as a fraction of its limit."""
        out = {"slew": slew(waveform, dt).norm(dim=-1) / slew_limit}
        if model is not None:
            turned = torch.stack([waveform.roll(turn, -1) for turn in range(turns)])
            out["nerve"] = (
                _Pns.apply(turned, *model, float(dt)).norm(dim=-1) / pns_limit
            )
        if bands:
            frequency, amplitude = spectrum(waveform, dt, window=spectrum_window)
            read = []
            for band in bands:
                inside = (frequency >= band.f_min - 1e-9) & (
                    frequency <= band.f_max + 1e-9
                )
                limit = spectrum_line if band.tolerance > 0.0 else spectrum_floor
                read.append(amplitude[:, inside].reshape(-1) / limit)
            out["band"] = torch.cat(read)
        return out

    def passes(waveform, measures, duration) -> bool:
        return (
            duration <= (samples - 1) * dt
            and float(waveform.detach().norm(dim=-1).max()) <= max_grad
            and float(measures["slew"].detach().max()) <= 1.0
            and (
                "nerve" not in measures
                or float(measures["nerve"].detach().max()) <= 1.01
            )
            and (
                "band" not in measures or float(measures["band"].detach().max()) <= 1.0
            )
        )

    before = len(start) * dt
    best_duration, best = before, None
    # The loop is the shared optimizer's; the design gives it the loss and
    # looks at each iterate before it is updated.
    from ._adam import adam

    seen = {}

    def loss_of(unknown):
        waveform, duration = played(unknown)
        measures = measured(waveform)
        loss = time_weight * duration / before
        loss = loss + _barrier(measures["slew"], 2e-3).mean()
        if "nerve" in measures:
            loss = loss + _barrier(measures["nerve"], 2e-3).mean()
        if "band" in measures:
            loss = loss + _barrier(measures["band"], 5e-3).mean()
        seen["iterate"] = (waveform, measures, float(duration.detach()))
        return loss

    def keep_shortest(_, __, ___):
        nonlocal best_duration, best
        waveform, measures, lasts = seen["iterate"]
        kept = math.ceil(lasts / dt - 1e-9) + 1
        if kept * dt < best_duration and passes(waveform, measures, lasts):
            best_duration, best = kept * dt, waveform.detach()[:kept].clone()

    adam(
        loss_of,
        unknown.detach(),
        iters=steps,
        step=learning_rate,
        monitor=keep_shortest,
    )

    improved = best is not None
    result = best.to(given) if improved else given
    if return_info:
        return Refined(result, improved, before, len(result) * dt, steps)
    return result


class Readout(NamedTuple):
    """What :func:`align_adc` returns: a waveform and the ADC window on it."""

    #: The waveform, ``(samples, 3)`` in T/m: the given one, played slower by
    #: ``stretch`` and after a rest of ``start - stretch * (its own start of
    #: the section)``.
    gradient: torch.Tensor
    #: When the ADC starts, in seconds from the waveform's start: a whole
    #: number of ADC raster steps.
    start: float
    #: Time between ADC samples, in seconds: a whole number of ADC raster steps.
    dwell: float
    #: Number of ADC samples.
    samples: int
    #: Where each ADC sample is taken, ``(samples, 2 or 3)`` in cycles per
    #: metre: the position at the middle of each dwell.
    k: torch.Tensor
    #: How much slower than given the waveform is played, 1 or more.
    stretch: float
    #: The farthest two neighbouring ADC samples lie apart, in cycles per
    #: metre.  Over ``1 / fov`` the readout aliases along its path.
    spacing: float = 0.0


def adc_dwell(bandwidth: float, adc_raster: float = 100e-9) -> float:
    """The longest time between ADC samples that is a whole number of ADC
    raster steps and no longer than ``1 / bandwidth`` (the sampling rate, in
    Hz); one raster step where the raster is coarser than that.
    (pypulseqpp, ``_raster_dwell``.)"""
    if not bandwidth > 0 or not adc_raster > 0:
        raise ValueError("the bandwidth and the ADC raster are positive")
    steps = max(1, math.floor(1.0 / bandwidth / adc_raster + 1e-9))
    return round(steps * adc_raster, 15)


def align_adc(
    k,
    g,
    *,
    bandwidth: float,
    samples: int | None = None,
    dt: float = 10e-6,
    adc_raster: float = 100e-9,
    dead_time: float = 0.0,
    section: tuple[int, int] | None = None,
    divisor: int = 1,
    gamma: float = GAMMA,
    fov: float | Sequence[float] | None = None,
) -> Readout:
    """Lay the ADC window of a readout exactly on a section of its path.

    An ADC lasts its number of samples times its dwell, and both the dwell and
    its start are whole numbers of ADC raster steps.  A waveform from
    :func:`traj_to_grad` or :func:`refine` lasts what the limits allow, on the
    gradient raster.  The two do not meet by themselves.  This plays the
    waveform slower by the little that is needed, and after a short rest where
    needed, so that the ADC starts when the waveform is at the first sample of
    the section and ends when it is at the last.

    The pieces are pypulseqpp's (``sequences/_readout/_trajectories.py``): the
    dwell on the ADC raster (``_raster_dwell``), the stretch of a waveform in
    time that keeps its area (``_stretch_gradient``), and the positions of the
    ADC samples (``_sample_gradient_trajectory``).  There the ADC is fitted
    inside the readout and what is left over stays at its end; here the
    stretch is chosen so that nothing is left over.

    Parameters
    ----------
    k : tensor ``(points, 2)`` or ``(points, 3)``
        The path the waveform was designed for, in cycles per metre.
    g : tensor ``(samples, 3)``
        The waveform, in T/m.
    bandwidth : float
        Sampling rate of the ADC in Hz.  The dwell is :func:`adc_dwell` of it.
    samples : int, optional
        Number of ADC samples.  Left out, the fewest that cover the section,
        rounded up to a multiple of ``divisor``; the stretch is then less than
        one dwell (times ``divisor``) over the section's duration.
    dt, adc_raster : float
        Gradient and ADC raster, in seconds.
    dead_time : float
        The earliest the ADC may start after the waveform's start, in seconds.
        The waveform rests at the path's first sample until the ADC can start
        there, so it is taken to start from rest, as :func:`slew` reads it.
    section : (first, last), optional
        Indices of the path's samples where the ADC starts and ends.  The
        whole path by default.
    divisor : int
        The number of samples is made a multiple of this where it is chosen
        here.
    fov : float, or one per axis of the path, optional
        The field of view in metres.  Given, a warning is raised where two
        neighbouring ADC samples lie farther apart than ``1 / fov``, which
        aliases along the readout.  Nothing is changed for it: the waveform
        and the window are the same with and without ``fov``.

    Returns
    -------
    :class:`Readout`: the waveform, the ADC's start, dwell and number of
    samples, the position of each sample, and the farthest two neighbouring
    samples lie apart (``spacing``, to check without the warning).

    Playing a waveform slower keeps its area, and its amplitude and its slew
    fall by the stretch.  Its spectrum moves down by the stretch too: read
    forbidden bands again where the stretch is not close to one.

    The dwell also sets how far apart neighbouring samples lie.  To keep them
    within ``1 / fov``, design the waveform with ``max_grad`` no larger than
    ``1 / (fov * gamma * adc_dwell(bandwidth))`` (pypulseqpp's ``max_speed``),
    or raise the bandwidth.  This function does neither by itself; with
    ``fov`` it says when it would have been needed.

    Where the ADC's start or end is not on the gradient raster, the waveform
    is at the section's first or last sample to within what it moves in a
    part of one gradient raster step, since its gradient is constant over a
    step.
    """
    k = torch.as_tensor(k)
    given = _waveform(g)
    if k.ndim != 2 or k.shape[-1] not in (2, 3) or given.ndim != 2:
        raise ValueError("a path is (points, 2 or 3) and its waveform (samples, 3)")
    if len(k) < 2 or len(given) < 1:
        raise ValueError("a path needs two samples and a waveform one")
    if samples is not None and samples < 1 or divisor < 1 or dead_time < 0:
        raise ValueError("samples and divisor are at least 1, the dead time 0")
    path = k.detach().to("cpu", torch.float64)
    start = _host(given)
    count = len(start)
    dwell = adc_dwell(bandwidth, adc_raster)

    # When the waveform is at the section's first and last sample: where the
    # fraction of its way equals the fraction of the path up to that sample.
    first, last = (0, len(path) - 1) if section is None else section
    first, last = first % len(path), last % len(path)
    if not first < last:
        raise ValueError(
            "a section runs from an earlier sample of the path to a later one"
        )
    edges = torch.arange(count + 1, dtype=torch.float64) * dt
    steps = start.norm(dim=-1) * gamma * dt
    # (A step of no length would leave the time of a place undefined.)
    steps = steps.clamp_min(1e-12 * float(steps.sum()))
    way = torch.cat([torch.zeros(1, dtype=torch.float64), steps.cumsum(0)])
    along = torch.cat(
        [
            torch.zeros(1, dtype=torch.float64),
            (path[1:] - path[:-1]).norm(dim=-1).cumsum(0),
        ]
    )
    if not float(way[-1]) > 0 or not float(along[-1]) > 0:
        raise ValueError("the waveform or the path does not move")
    traced = torch.cat(
        [torch.zeros(1, 3, dtype=torch.float64), start.cumsum(0) * (gamma * dt)]
    )
    target = torch.zeros(len(path), 3, dtype=torch.float64)
    target[:, : path.shape[1]] = path - path[0]

    def reaches(sample: int) -> float:
        """When the waveform is at a sample of the path."""
        if sample == 0:
            return 0.0
        if sample == len(path) - 1:
            return count * dt
        about = _interp(edges, way / way[-1], (along[sample] / along[-1]).reshape(1))
        # The waveform does not trace the path to the last digit, so take the
        # nearest place of its way within a few raster steps of there.
        step = int(float(about) / dt)
        lo, hi = max(step - 8, 0), min(step + 9, count)
        a, b = traced[lo:hi], traced[lo + 1 : hi + 1]
        part = ((target[sample] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(
            -1
        ).clamp_min(1e-300)
        part = part.clamp(0.0, 1.0)
        nearest = (target[sample] - a - part[:, None] * (b - a)).norm(dim=-1).argmin()
        return float(edges[lo + nearest] + part[nearest] * dt)

    enters, leaves = reaches(first), reaches(last)
    lasts = leaves - enters

    if samples is None:
        samples = max(1, math.ceil(lasts / dwell - 1e-9))
        samples = -(-samples // divisor) * divisor
    window = samples * dwell
    if window < lasts * (1.0 - 1e-9):
        raise ValueError(
            f"the section takes {lasts * 1e3:.3f} ms at the waveform's limits and "
            f"{samples} samples of {dwell * 1e6:g} us last {window * 1e3:.3f} ms: at "
            f"least {math.ceil(lasts / dwell - 1e-9)} samples are needed, or a lower "
            "bandwidth"
        )
    stretch = window / lasts
    if stretch - 1.0 < 1e-9:
        stretch = 1.0
    begin = math.ceil(max(stretch * enters, dead_time) / adc_raster - 1e-6) * adc_raster
    begin = round(begin, 15)
    rest = begin - stretch * enters
    if rest < 1e-6 * adc_raster:
        rest = 0.0
    if stretch == 1.0 and rest == 0.0:
        slower, position = given, traced
    else:
        # pypulseqpp's _stretch_gradient: the position at the new raster's
        # edges, read from the given waveform's, and its steps.
        total = math.ceil((rest + stretch * count * dt) / dt - 1e-9)
        asked = (torch.arange(total + 1, dtype=torch.float64) * dt - rest) / stretch
        position = _interp(traced, edges, asked.clamp(0.0, count * dt))
        slower = (torch.diff(position, dim=0) / (gamma * dt)).to(given)
        edges = torch.arange(total + 1, dtype=torch.float64) * dt
    # pypulseqpp's _sample_gradient_trajectory: the middle of each dwell.
    times = begin + (torch.arange(samples, dtype=torch.float64) + 0.5) * dwell
    taken = path[0] + _interp(position, edges, times)[:, : path.shape[1]]
    apart = torch.diff(taken, dim=0)
    spacing = float(apart.norm(dim=-1).max()) if samples > 1 else 0.0
    if fov is not None:
        if isinstance(fov, int | float):
            fov = (float(fov),) * path.shape[1]
        extent = torch.tensor([float(f) for f in fov], dtype=torch.float64)
        if extent.shape != (path.shape[1],) or not bool((extent > 0).all()):
            raise ValueError("the field of view is positive, one or one per axis")
        # In units of what the field of view allows: 1 is the limit.
        over = float((apart * extent).norm(dim=-1).max()) if samples > 1 else 0.0
        if over > 1.0 + 1e-9:
            allowed = 1.0 / (float(extent.max()) * gamma * dwell)
            warnings.warn(
                f"neighbouring ADC samples lie up to {over:.2f} times 1 / fov "
                f"apart ({spacing:.3g} cycles/m), so the readout aliases along "
                "its path.  Raise the bandwidth, or design the waveform with "
                f"max_grad no larger than {allowed * 1e3:.3g} mT/m "
                "(1 / (fov * gamma * dwell)).  The waveform is returned as it is.",
                stacklevel=2,
            )
    return Readout(slower, begin, dwell, int(samples), taken.to(k), stretch, spacing)


def _hold(pns_hold: str) -> tuple[float, float]:
    """How a nerve model is held, as the library reads it: the solves per
    duration, and whether by cuts."""
    if pns_hold not in ("cuts", "slew"):
        raise ValueError('a nerve model is held by "cuts" or by "slew"')
    return (60.0, 1.0) if pns_hold == "cuts" else (8.0, 0.0)


def _eddies(time_constants) -> tuple[float, float, float, float]:
    """Time constants as the library reads them: their number, then three."""
    constants = [float(c) for c in time_constants]
    if len(constants) > 3:
        raise ValueError("up to three eddy-current time constants are nulled")
    return (float(len(constants)), *constants, *[0.0] * (3 - len(constants)))


def eddy_residual(
    g, dt: float, time_constants, *, start: float = 0.0, end: float = 0.0
) -> torch.Tensor:
    """What a waveform leaves of eddy currents at its end, per time constant.

    An eddy current of time constant ``c`` is driven by every step of the
    gradient and decays as ``exp(-t / c)``; at the end of the waveform what
    is left is ``sum_j step_j exp(-(time from step j to the end) / c)``
    (the model of EN-CODE, Aliotta, Moulin, Ennis, Magn Reson Med 2018).
    It is in T/m: the single step, taken at the very end, that would leave
    as much.  Differentiable.

    Parameters
    ----------
    g : tensor ``(..., samples)``
        The waveform in T/m; time is the last dimension.
    dt : float
        The raster, in seconds.
    time_constants : floats, in seconds
    start, end : float
        The amplitude before and after the waveform, in T/m.

    Returns
    -------
    tensor ``(..., constants)``.  A real coil has several time constants and
    amplitudes, which only a measurement gives.
    """
    g = torch.as_tensor(g)
    if not g.is_floating_point():
        g = g.to(torch.float64)
    if g.ndim < 1 or g.shape[-1] == 0:
        raise ValueError("a waveform is (..., samples), with at least one sample")
    first = torch.full_like(g[..., :1], float(start))
    last = torch.full_like(g[..., :1], float(end))
    steps = torch.diff(torch.cat([first, g, last], dim=-1), dim=-1)
    left = torch.arange(g.shape[-1], -1, -1, dtype=torch.float64, device=g.device) * dt
    constants = torch.as_tensor(time_constants, dtype=torch.float64, device=g.device)
    decay = torch.exp(-left / constants.reshape(-1, 1)).to(g.dtype)
    return steps @ decay.T


def _parts(parts, dt: float, origin: str) -> list[float]:
    """Parts of a lobe as the library reads them: how many, then for each of
    four its start, end and time zero and its three moments (NaN: free)."""
    parts = list(parts)
    if len(parts) > 4:
        raise ValueError("moments are asked over four parts of a lobe at most")
    windows = [float(len(parts))]
    for part in parts:
        part = Part(*part)
        inside = [None if m is None else float(m) for m in part.moments]
        if len(inside) > 3 or not inside:
            raise ValueError("the moments of a part are of order 0, 1 and 2")
        edges = (float(part.start), float(part.end))
        if any(abs(t / dt - round(t / dt)) > 1e-6 for t in edges):
            raise ValueError("a part starts and ends on the raster")
        late = origin == "end"
        if not edges[0] < edges[1] or (edges[1] > 0.0 if late else edges[0] < 0.0):
            raise ValueError(
                "a part ends after it starts, at times from the lobe's start "
                'or, with origin="end", before its end'
            )
        inside += [None] * (3 - len(inside))
        windows += [*edges, float(part.zero)]
        windows += [math.nan if m is None else m for m in inside]
    return windows + [0.0] * (25 - len(windows))


def lobe(
    moments: Sequence[float | None],
    *,
    max_grad: float,
    max_slew: float,
    dt: float = 10e-6,
    start: float = 0.0,
    end: float = 0.0,
    origin: str = "start",
    pns_model=None,
    pns_limit: float = 0.9,
    pns_hold: str = "cuts",
    axis: int | None = None,
    samples: int | None = None,
    eddy_nulled: Sequence[float] = (),
    parts: Sequence[Part] = (),
    dtype: torch.dtype = torch.float64,
    return_steps: bool = False,
):
    """The shortest gradient lobe with given moments.

    A lobe of free shape on one axis: a spoiler or rewinder (a given area),
    a flow-compensated or velocity-encoding lobe (area and first moment), an
    acceleration-compensated one (second moment too), or a bridge between two
    amplitudes.  The moments are met exactly, to rounding; the amplitude, the
    slew and, with a nerve model, the nerve response stay within their
    limits.

    The problem is GrOpt's (Loecher, Middione, Ennis, Magn Reson Med 2020):
    for a number of samples, find any waveform within every constraint by the
    alternating direction method of multipliers; the shortest lobe is the
    smallest number of samples for which one is found.  It is written from
    the paper; GrOpt's code is GPL and was not read.  A nerve model is one
    more constraint of that problem (``pns_hold="cuts"``): the response is
    convex in the waveform, so wherever it is over the limit its tangent
    there is a linear bound every lobe within the limit meets, and bounds
    are added until none is missing.  Against an exact linear program the
    lobes are the shortest there are, or one raster step longer.

    Parameters
    ----------
    moments : (M0, M1, M2)
        The moments ``\\int g(t) t^k dt`` the lobe is to have, in
        T/m s^(k+1) as :func:`moments` returns them; ``None`` for one that is
        free, and fewer than three for the lower ones alone.  A k-space area
        in cycles per metre is ``GAMMA`` times the zeroth.
    max_grad, max_slew, dt : float
        Limits on the amplitude (T/m) and the slew (T/m/s), and the raster.
    start, end : float
        The amplitude before and after the lobe, in T/m: the lobe's first and
        last step are counted from and to them.
    origin : "start" or "end"
        Where time is zero for the moments: the lobe's start, or its end (for
        a lobe that prepares an echo right after it).
    pns_model, pns_limit
        A :class:`SafeModel` or :class:`ChronaxieModel`, and the response to
        stay under.  The lobe is read alone, from rest at ``start``.
    pns_hold : "cuts" or "slew"
        How the nerve model is held.  ``"cuts"`` holds the model itself and
        ends at or under the limit.  ``"slew"`` is :func:`traj_to_grad`'s
        rule, the slew limit lowered over the millisecond before every
        sample over the limit: lobes 10 to 70 % longer, up to a hundredth
        over the limit, and 2 to 100 times quicker to find.
    axis : 0, 1, 2, optional
        The scanner axis the lobe is played on, for the nerve model.  Left
        out, the response stays under the limit on whichever axis.
    samples : int, optional
        A lobe of exactly this many samples instead of the shortest: for a
        lobe that has to end with another (see :func:`lobes`).  Where the
        lobe has room it is the smoothest one, the solver's first step.  An
        error where no lobe of this length is found.
    parts : up to four :class:`Part`
        Moments over parts of the lobe, next to those of the whole: of the
        samples from a part's ``start`` to its ``end`` (s, on the raster,
        from the lobe's start, or before its end and negative with
        ``origin="end"``), with time counted from its ``zero``.  For a lobe
        that does two things in turn (encodes a velocity, then spoils), or
        that is to be flow compensated at each of two echoes.  Met exactly,
        as the moments of the whole; the lobe is at least as long as its
        parts reach.  All moments together are 18 at most.
    eddy_nulled : up to three time constants in seconds
        For each, the eddy currents the lobe leaves at its end are nulled, as
        :func:`eddy_residual` reads them.
    dtype : torch.dtype
        Of the result.  Double by default: in single precision the moments
        are met to seven digits.
    return_steps : bool
        Also return the solver's steps, over all the durations tried.

    Returns
    -------
    tensor ``(samples,)``, in T/m: the lobe on its axis.  Empty where nothing
    is asked.

    The duration is the shortest for which the solver found a waveform, which
    can be a raster step or two above the shortest there is.  The nerve
    response is a model's; the scanner's own check decides.
    """
    asked = [None if m is None else float(m) for m in moments]
    if len(asked) > 3:
        raise ValueError("the moments are of order 0, 1 and 2")
    asked += [None] * (3 - len(asked))
    if origin not in ("start", "end"):
        raise ValueError('time is counted from the lobe\'s "start" or its "end"')
    if axis is not None and axis not in (0, 1, 2):
        raise ValueError("the axis is 0, 1 or 2")
    if samples is not None and not 1 <= int(samples) <= 200000:
        raise ValueError("a lobe has between 1 and 200000 samples")
    kind, coefficients = (-1, None) if pns_model is None else _coefficients(pns_model)
    rounds, cuts = _hold(pns_hold)
    settings = (ctypes.c_double * 41)(
        float(dt),
        float(max_grad),
        float(max_slew),
        float(start),
        float(end),
        float(origin == "end"),
        -1.0 if axis is None else float(axis),
        float(pns_limit),
        rounds,
        4000.0,
        0.0 if samples is None else float(int(samples)),
        *_eddies(eddy_nulled),
        cuts,
        *_parts(parts, dt, origin),
    )
    wanted = (ctypes.c_double * 3)(*(math.nan if m is None else m for m in asked))
    result, samples, steps = ctypes.c_void_p(), ctypes.c_int64(), ctypes.c_int64()
    lib = _library()
    _check(
        lib.mrlang_cpu_design_lobe(
            settings,
            wanted,
            kind,
            coefficients,
            ctypes.byref(result),
            ctypes.byref(samples),
            ctypes.byref(steps),
        )
    )
    rows = torch.empty(samples.value, 3, dtype=torch.float64)
    lib.mrlang_cpu_design_take(result, rows.data_ptr() if samples.value else None)
    g = rows[:, 0].to(dtype).contiguous()
    return (g, steps.value) if return_steps else g


def lobes(
    moments: Sequence[Sequence[float | None]],
    *,
    max_grad: float,
    max_slew: float,
    dt: float = 10e-6,
    start: Sequence[float] = (0.0, 0.0, 0.0),
    end: Sequence[float] = (0.0, 0.0, 0.0),
    origin: str = "start",
    pns_model=None,
    pns_limit: float = 0.9,
    pns_hold: str = "cuts",
    parts: Sequence[Sequence[Part]] = ((), (), ()),
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Lobes on the three axes that end together.

    What sits between two events of a sequence: a slice rephaser, a phase
    encoding and a readout prephaser, or the three rewinders before a
    spoiler.  Each axis has its own moments; the block is as long as the
    longest of the three shortest lobes (:func:`lobe`), and the other two are
    designed again at that length, where they come out smoother and lower
    than their shortest.

    Parameters
    ----------
    moments : three rows of (M0, M1, M2)
        Per axis, as for :func:`lobe`.  An axis with nothing asked (and zero
        ``start`` and ``end``) stays at zero.
    max_grad, max_slew, dt
        Limits per axis and the raster, as for :func:`lobe`.
    start, end : three floats
        The amplitudes before and after the block on each axis, in T/m.
    origin : "start" or "end"
        Where time is zero for the moments.
    pns_model, pns_limit
        A nerve model and the response to stay under.  The response read is
        that of the three lobes played together, as
        ``pns(g, model, dt).norm(dim=-1)``.
    pns_hold : "cuts" or "slew"
        ``"cuts"``: the three axes are one problem and their response
        together is its constraint, held as :func:`lobe` holds one axis.
        The block is then the shortest there is to within a hundredth
        (measured against an exact program: 0 to 2 raster steps over), and
        which axis takes how much of the limit, and when, is part of the
        answer.  ``"slew"``: each axis is held on its own by the slew rule,
        and where the three together are over the limit all are held lower
        by the ratio and designed again; quicker, and up to 60 % longer.

    parts : three lists of :class:`Part`
        Per axis, moments over parts of its lobe, as for :func:`lobe`.

    Returns
    -------
    tensor ``(samples, 3)``, in T/m.

    The limits are per axis: a block that must stay within one limit for any
    rotation takes ``max_grad`` and ``max_slew`` divided by the square root
    of three.
    """
    rows = [tuple(row) for row in moments]
    start, end = _per_axis(start, "start"), _per_axis(end, "end")
    if len(rows) != 3:
        raise ValueError("the moments are one row per axis: three rows")
    parts = [list(axis) for axis in parts]
    if len(parts) != 3:
        raise ValueError("the parts are one list per axis: three lists")
    limits = dict(max_grad=max_grad, max_slew=max_slew, dt=dt, origin=origin)
    if origin not in ("start", "end"):
        raise ValueError('time is counted from the block\'s "start" or its "end"')
    if pns_model is not None and _hold(pns_hold)[1]:
        # One problem for the three axes, with their response together held.
        asked = []
        for axis in range(3):
            if len(rows[axis]) > 3:
                raise ValueError("the moments are of order 0, 1 and 2")
            wanted = [math.nan if m is None else float(m) for m in rows[axis]]
            asked += [start[axis], end[axis], *wanted, *[math.nan] * (3 - len(wanted))]
            asked += _parts(parts[axis], dt, origin)
        kind, coefficients = _coefficients(pns_model)
        settings = (ctypes.c_double * 7)(
            float(dt),
            float(max_grad),
            float(max_slew),
            float(origin == "end"),
            float(pns_limit),
            _hold(pns_hold)[0],
            4000.0,
        )
        result, samples, steps = ctypes.c_void_p(), ctypes.c_int64(), ctypes.c_int64()
        lib = _library()
        _check(
            lib.mrlang_cpu_design_lobes(
                settings,
                (ctypes.c_double * 90)(*asked),
                kind,
                coefficients,
                ctypes.byref(result),
                ctypes.byref(samples),
                ctypes.byref(steps),
            )
        )
        block = torch.empty(samples.value, 3, dtype=torch.float64)
        lib.mrlang_cpu_design_take(result, block.data_ptr() if samples.value else None)
        return block.to(dtype)
    held = float(pns_limit)
    for _ in range(6):
        nerve = {}
        if pns_model is not None:
            nerve = dict(pns_model=pns_model, pns_limit=held, pns_hold=pns_hold)

        def one(axis, nerve=nerve, **more):
            return lobe(
                rows[axis],
                start=start[axis],
                end=end[axis],
                parts=parts[axis],
                axis=axis if pns_model is not None else None,
                **limits,
                **nerve,
                **more,
            )

        shortest = [one(axis) for axis in range(3)]
        length = max(len(g) for g in shortest)
        block = torch.zeros(length, 3, dtype=torch.float64)
        for axis in range(3):
            asked = start[axis] != 0.0 or end[axis] != 0.0 or len(shortest[axis]) > 0
            asked = asked or bool(parts[axis])
            if len(shortest[axis]) == length:
                block[:, axis] = shortest[axis]
            elif asked:
                block[:, axis] = one(axis, samples=length)
        if pns_model is None or length == 0:
            break
        # Read from rest at the amplitudes before the block, as each lobe is.
        resting = block - torch.tensor(start, dtype=torch.float64)
        together = float(pns(resting, pns_model, dt).norm(dim=-1).max())
        # A hundredth over is what a single lobe is held to as well.
        if together <= 1.01 * pns_limit:
            break
        held *= 0.98 * pns_limit / together
    else:
        raise ValueError(
            "the three lobes together stay over the nerve limit; lower the slew limit"
        )
    return block.to(dtype)


class RfPower(NamedTuple):
    """What :func:`rf_power` returns, each ``(...)`` for pulses ``(..., samples)``."""

    #: Integral of ``|b1|^2``, in T^2 s.
    energy: torch.Tensor
    #: Largest ``|b1|^2``, in T^2: the square of the peak B1 of one channel.
    peak_power: torch.Tensor
    #: ``sqrt(energy / duration)``, in T.
    rms: torch.Tensor


def _pulse(b1, channel_dim: int | None) -> torch.Tensor:
    """A pulse as ``(..., channels, samples)``, complex."""
    b1 = torch.as_tensor(b1)
    if not b1.is_complex():
        b1 = b1.to(torch.promote_types(b1.dtype, torch.complex64))
    if b1.ndim < 1 or (channel_dim is not None and b1.ndim < 2):
        raise ValueError("a pulse is (..., samples), or with channels one axis more")
    if channel_dim is None:
        return b1.unsqueeze(-2)
    if channel_dim % b1.ndim == b1.ndim - 1:
        raise ValueError("the last axis of a pulse is time")
    return b1.movedim(channel_dim, -2)


def rf_power(
    b1, dt: float, *, duration: float | None = None, channel_dim: int | None = None
) -> RfPower:
    """Energy, peak power and RMS amplitude of a pulse.

    As pypulseqpp's ``calc_rf_power`` (MATLAB Pulseq's ``calcRfPower``), for a
    pulse already on its raster and in tesla: the power at a sample is
    ``|b1|^2``, summed over the channels of a parallel-transmit pulse without
    interference between them.  Everything can be differentiated by ``b1``.

    Parameters
    ----------
    b1 : tensor ``(..., samples)``, complex or real
        The pulse, in tesla.
    dt : float
        Its raster, in seconds.
    duration : float, optional
        What the RMS is taken over, in seconds: the pulse's own length by
        default, or a repetition time for the RMS B1 of a sequence that plays
        this pulse once per repetition.
    channel_dim : int, optional
        The axis that counts transmit channels, where there is one.
    """
    pulse = _pulse(b1, channel_dim)
    power = (pulse.real**2 + pulse.imag**2).sum(dim=-2)
    energy = power.sum(dim=-1) * dt
    lasts = pulse.shape[-1] * dt if duration is None else float(duration)
    if not lasts > 0.0:
        raise ValueError("a pulse has samples, and a duration is positive")
    return RfPower(energy, power.amax(dim=-1), torch.sqrt(energy / lasts))


class VopModel(NamedTuple):
    """Virtual observation points, and optional global SAR matrices
    (pypulseqpp, ``safety.VopModel``).

    SAR is ``v^H Q v`` for the channels' drives ``v`` and a matrix ``Q``.
    """

    #: Hermitian matrices ``(N, channels, channels)``, in W/kg per unit drive
    #: squared.
    vops: torch.Tensor
    #: One matrix ``(channels, channels)``, or one per body model
    #: ``(B, channels, channels)``, in the same unit.
    global_matrix: torch.Tensor | None = None


class Sar(NamedTuple):
    """What :func:`sar` returns, each ``(...)`` for pulses ``(..., samples)``."""

    #: The largest SAR over the virtual observation points, in W/kg: an upper
    #: bound on the peak local SAR.
    local: torch.Tensor
    #: Which point has it.
    vop: torch.Tensor
    #: SAR of every point, ``(..., N)``.
    per_vop: torch.Tensor
    #: The largest global SAR over the body models, in W/kg; None without a
    #: global matrix.
    whole: torch.Tensor | None


def _hermitian(matrices, what: str, like: torch.Tensor) -> torch.Tensor:
    matrices = torch.as_tensor(matrices).to(like.device, like.dtype)
    if matrices.ndim == 2:
        matrices = matrices[None]
    if (
        matrices.ndim != 3
        or matrices.shape[1] != matrices.shape[2]
        or len(matrices) == 0
    ):
        raise ValueError(
            f"{what} are (N, channels, channels), not {tuple(matrices.shape)}"
        )
    scale = max(float(matrices.detach().abs().max()), 1e-300)
    if float((matrices - matrices.mH).detach().abs().max()) > 1e-6 * scale:
        raise ValueError(f"{what} must be Hermitian")
    return 0.5 * (matrices + matrices.mH)


def sar(
    b1,
    model: VopModel,
    dt: float,
    *,
    drive_per_tesla,
    shim=None,
    duration: float | None = None,
    channel_dim: int | None = None,
    safety_factor: float = 1.0,
    global_safety_factor: float = 1.0,
) -> Sar:
    """Local and global SAR of a pulse, from virtual observation points.

    As pypulseqpp's ``safety.check_sar`` computes it for the pulses of a
    window (``src/cpp/pulseq/rf_safety.cpp``, ``deposit`` and ``take``): the
    drive of channel ``c`` is ``drive_c * shim_c * b1_c(t)``, the energy a
    point takes is the sum over time of ``v^H Q v dt``, and the SAR that
    energy over the window's duration.  Everything can be differentiated by
    ``b1`` and by the shim.

    Parameters
    ----------
    b1 : tensor ``(..., samples)``, complex or real
        The pulse, in tesla.  With ``channel_dim``, one waveform per channel;
        without, the one waveform is played on every channel through the shim.
    model : VopModel
        The points and, optionally, the global matrices.
    dt : float
        The pulse's raster, in seconds.
    drive_per_tesla : float or one per channel
        Channel drive per tesla of pulse amplitude, in the points' drive unit.
    shim : one complex weight per channel, optional
        Equal weights of magnitude ``1 / sqrt(channels)`` by default, whose
        squares sum to one as a shim's do.
    duration : float, optional
        The time the energy is averaged over, in seconds: the pulse's own
        length by default (the SAR while it plays), or the repetition time of
        a sequence that plays it once per repetition.
    safety_factor, global_safety_factor : float
        Factors, at least 1, the local and the global SAR are multiplied by.

    The numbers are as good as the model: the scanner's own SAR supervision
    decides.
    """
    pulse = _pulse(b1, channel_dim)
    vops = _hermitian(model.vops, "the virtual observation points", pulse)
    channels = vops.shape[1]
    if pulse.shape[-2] not in (1, channels):
        raise ValueError(
            f"a pulse plays {pulse.shape[-2]} channels, and the points "
            f"describe {channels}"
        )
    if min(safety_factor, global_safety_factor) < 1.0:
        raise ValueError("a safety factor is at least 1")
    weights = (
        torch.full((channels,), channels**-0.5, dtype=pulse.dtype, device=pulse.device)
        if shim is None
        else torch.as_tensor(shim).to(pulse.device, pulse.dtype).reshape(-1)
    )
    drive = torch.as_tensor(drive_per_tesla, device=pulse.device).to(pulse.real.dtype)
    drive = (
        drive.reshape(-1).expand(channels) if drive.numel() == 1 else drive.reshape(-1)
    )
    if len(weights) != channels or len(drive) != channels:
        raise ValueError(
            f"the shim and the drive weigh the points' {channels} channels"
        )
    lasts = pulse.shape[-1] * dt if duration is None else float(duration)
    if not lasts > 0.0:
        raise ValueError("a pulse has samples, and a duration is positive")
    # M = sum over time of v v^H dt; a point's energy is Re tr(Q M).
    played = pulse * (drive * weights)[:, None]
    deposited = torch.einsum("...it,...jt->...ij", played, played.conj()) * dt

    def taken(matrices):
        return torch.einsum("kij,...ji->...k", matrices, deposited).real / lasts

    per_vop = taken(vops) * safety_factor
    local, vop = per_vop.max(dim=-1)
    whole = None
    if model.global_matrix is not None:
        bodies = _hermitian(model.global_matrix, "the global SAR matrices", pulse)
        if bodies.shape[1] != channels:
            raise ValueError(
                "the global SAR matrices describe other channels than the points"
            )
        whole = (taken(bodies) * global_safety_factor).amax(dim=-1)
    return Sar(local, vop, per_vop, whole)


def slr(
    flip: float,
    *,
    duration: float,
    dt: float = 1e-6,
    time_bandwidth: float = 4.0,
    kind: str = "st",
    filter: str = "ls",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = False,
    root_flip: bool = False,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A slice-selective pulse by the Shinnar-Le Roux algorithm.

    pypulseqpp's ``make_slr_pulse`` (``_rf_pulses.py``, ``_slr.py``), which
    follows SigPy's ``sigpy.mri.rf.slr`` and Pauly's ``rf_tools``: the pulse
    whose slice profile is a filter with the given ripples.  It selects a
    band ``time_bandwidth / duration`` wide, in Hz.

    Parameters
    ----------
    flip : float
        Flip angle, in rad.
    duration : float
        Length of the pulse, in seconds; ``round(duration / dt)`` samples.
    dt : float
        Raster of the pulse, in seconds.
    time_bandwidth : float
        Duration times bandwidth: a higher one gives sharper edges and a
        higher peak.
    kind : ``"st"``, ``"ex"``, ``"se"``, ``"inv"`` or ``"sat"``
        Small-tip, 90 degree excitation, spin echo, inversion or saturation.
        It decides how the ripples of the profile become those of the filter,
        and all but ``"st"`` invert the full Bloch equation.
    filter : ``"ls"``, ``"pm"``, ``"min"``, ``"max"`` or ``"ms"``
        Least-squares filter; equiripple filter with linear phase (``"pm"``,
        by the Parks-McClellan program of SciPy), minimum phase (most of the
        energy at the end, as an excitation with little to rephase wants) or
        maximum phase (at the start); or a windowed sinc.  The centre of the
        band gets ``flip`` exactly, and an equiripple filter ripples there as
        much as elsewhere, so the rest of its band can lie up to twice the
        ripple below.
    passband_ripple, stopband_ripple : float
        Ripples of the slice profile, as fractions.
    cancel_alpha_phase : bool
        Design an excitation whose profile's phase from the pulse itself is
        cancelled (needs ``kind="ex"``).
    root_flip : bool
        Lower the peak by flipping roots of the filter (Sharma, Lustig and
        Grissom, 2016): every subset of the passband's roots is tried.  The
        flip keeps its profile's magnitude, not its phase, so this suits
        refocusing between crushers, inversion and saturation.

    Returns
    -------
    tensor ``(samples,)``, complex
        The pulse, in tesla.  Without ``root_flip`` it is scaled so that its
        area is ``flip``; with it, from the flip its kind is designed for
        (90 or 180 degrees), since the area of a pulse whose phase winds is
        no measure of its flip.

    The flip and the peak reach the scanner's own checks in the end:
    `rf_power` and `sar` read what a pulse costs.
    """
    # Here and not at the top: the design is in NumPy, which the rest of
    # mrlang does without.
    from . import _slr

    if not duration > 0.0 or not dt > 0.0:
        raise ValueError("a pulse's duration and raster are positive")
    samples = round(duration / dt)
    if samples < 4:
        raise ValueError("a pulse spans at least four samples of its raster")
    waveform = _slr.design_slr(
        samples,
        float(time_bandwidth),
        pulse_type=kind,
        filter_type=filter,
        passband_ripple=float(passband_ripple),
        stopband_ripple=float(stopband_ripple),
        cancel_alpha_phase=bool(cancel_alpha_phase),
        root_flip=bool(root_flip),
    )
    pulse = torch.as_tensor(waveform)
    if root_flip:
        # Radians per sample at the nominal flip (make_slr_pulse, _play_slr).
        turns = pulse * (flip / _slr.NOMINAL_FLIP[kind]) / (2.0 * math.pi)
    else:
        # pypulseqpp's make_arbitrary_rf: the area is the flip.
        turns = pulse / pulse.sum().abs() * (flip / (2.0 * math.pi))
    return (turns / (dt * gamma)).to(dtype)


def verse(b1, gradient, *, dt: float, source_dt: float | None = None) -> torch.Tensor:
    """A pulse designed under a constant gradient, played under another
    gradient waveform (VERSE: Conolly, Nishimura, Macovski and Glover, 1988).

    pypulseqpp's ``_verse_to_trapezoid`` (``_rf_pulses.py``) for any waveform:
    the pulse is read at the place in excitation k-space each sample of the
    gradient has reached, and scaled with the gradient there, so that every
    place receives what it received before.  On resonance the slice is
    unchanged; off resonance it is not (see `min_time_verse`).

    Parameters
    ----------
    b1 : tensor ``(samples,)``, complex
        The pulse under a constant gradient, in tesla (any unit comes back).
    gradient : tensor ``(new samples,)``
        The gradient the pulse will be played under, at the samples of the new
        pulse; one sign throughout.  Its area selects the slice: the area of
        the constant gradient times the pulse's duration keeps the thickness.
    dt : float
        Raster of the new pulse and of ``gradient``, in seconds.
    source_dt : float, optional
        Raster of ``b1``; ``dt`` by default.

    Returns
    -------
    tensor ``(new samples,)``
        The pulse, with the flip of ``b1``.  pypulseqpp scales by the
        gradient over its maximum instead, and leaves the flip to the event's
        own scaling; the two differ by one factor.
    """
    pulse = torch.as_tensor(b1)
    played = torch.as_tensor(gradient).to(pulse.real.dtype)
    if pulse.ndim != 1 or played.ndim != 1:
        raise ValueError("a pulse and the gradient it is played under are 1-D")
    size = played.abs()
    total = size.sum()
    if not float(total) > 0.0:
        raise ValueError("the gradient of a VERSE pulse has no area")
    if float(played.min()) < 0.0 < float(played.max()):
        raise ValueError("the gradient of a VERSE pulse keeps one sign")
    place = (size.cumsum(0) - 0.5 * size) / total
    centres = (torch.arange(len(pulse), dtype=place.dtype) + 0.5) / len(pulse)
    kind = pulse.dtype if pulse.is_complex() else torch.complex128
    read = _interp(torch.view_as_real(pulse.to(kind)), centres, place)
    flat = total * dt / (len(pulse) * (dt if source_dt is None else source_dt))
    return torch.view_as_complex(read.contiguous()) * (size / flat)


class Verse(NamedTuple):
    """A pulse and the gradient it is played under, with what was traded."""

    #: The pulse ``(samples,)``, in tesla, on its raster.
    b1: torch.Tensor
    #: The gradient ``(gradient samples,)``, in T/m, on the gradient raster;
    #: it starts and ends at rest.
    gradient: torch.Tensor
    #: The gradient at each sample of the pulse, in T/m.
    played: torch.Tensor
    #: Slice shift per hertz of off-resonance at each sample of the pulse, as
    #: a multiple of the shift under the constant gradient: where it is 3, a
    #: spin 100 Hz off is excited as if the slice lay three times as far off
    #: as it would for the pulse given.  A constant-gradient pulse has 1
    #: throughout, and its slice moves without changing shape.  Infinite
    #: where the gradient rests, which is where the pulse is zero.
    shift: torch.Tensor
    #: `shift` averaged over the pulse with the pulse's amplitude as weight.
    mean_shift: float


def min_time_verse(
    b1,
    gradient: float,
    *,
    dt: float,
    max_b1: float,
    max_grad: float,
    max_slew: float,
    grad_dt: float = 10e-6,
    gamma: float = GAMMA,
) -> Verse:
    """The shortest pulse and gradient pair that excite what a given pulse
    excites under a constant gradient, within a peak B1, a gradient and a
    slew limit (time-optimal VERSE).

    The method of Lee, Lustig, Grissom and Pauly (MRM 61:1471, 2009), written
    from the paper: along excitation k-space the pulse-to-gradient ratio
    ``W`` is fixed, so a peak B1 is a gradient limit ``max_b1 / |W|`` that
    varies along the path, and the fastest gradient under it is a
    time-optimal sweep: here the sweep of `traj_to_grad`, on a straight path,
    with that limit.  The pulse follows by `verse`.

    Where the pulse is strong the gradient is lowered, and a lower gradient
    moves the slice further per hertz of off-resonance: the pulse's centre
    and its edges then excite slices displaced by different amounts, which
    blurs the profile off resonance.  `Verse.shift` says by how much.

    Parameters
    ----------
    b1 : tensor ``(samples,)``, complex
        The pulse under the constant gradient, in tesla.
    gradient : float
        That gradient, in T/m.
    dt : float
        Raster of the pulse, given and returned, in seconds.
    max_b1 : float
        Peak B1 allowed, in tesla.
    max_grad, max_slew : float
        Limits of the gradient, in T/m and T/m/s.
    grad_dt : float
        Gradient raster, in seconds: a multiple of ``dt``.
    """
    given = torch.as_tensor(b1)
    pulse = given.to(torch.complex128)
    if pulse.ndim != 1 or len(pulse) < 4:
        raise ValueError("a pulse is (samples,), with at least four samples")
    if not (max_b1 > 0.0 and gradient != 0.0):
        raise ValueError("the peak B1 and the constant gradient are not zero")
    per = grad_dt / dt
    if abs(per - round(per)) > 1e-9 or round(per) < 1:
        raise ValueError("the gradient raster is a multiple of the pulse's raster")
    per = round(per)
    samples = len(pulse)
    flat = abs(float(gradient))
    # The path: a straight line through excitation k-space, with a sample at
    # each edge between two samples of the pulse.
    length = gamma * flat * samples * dt
    path = torch.zeros(samples + 1, 3, dtype=torch.float64)
    path[:, 2] = torch.linspace(0.0, length, samples + 1, dtype=torch.float64)
    centres = (torch.arange(samples, dtype=torch.float64) + 0.5) / samples
    edges = torch.arange(samples + 1, dtype=torch.float64) / samples
    ratio = _interp(pulse.abs(), centres, edges) / flat
    cap = (max_b1 / ratio.clamp_min(max_b1 / max_grad)).clamp_max(max_grad)
    for _ in range(6):
        swept = traj_to_grad(path, max_grad=cap, max_slew=max_slew, dt=grad_dt)[:, 2]
        # The gradient between its samples, as a scanner plays it: straight
        # lines through the samples' centres, from and to rest.
        times = (torch.arange(len(swept), dtype=torch.float64) + 0.5) * grad_dt
        times = torch.cat([times.new_zeros(1), times, times[-1:] + 0.5 * grad_dt])
        values = torch.cat([swept.new_zeros(1), swept, swept.new_zeros(1)])
        at = (torch.arange(len(swept) * per, dtype=torch.float64) + 0.5) * dt
        played = _interp(values.to(torch.float64), times, at)
        shaped = verse(pulse, played, dt=dt)
        peak = float(shaped.abs().max())
        if peak <= max_b1:
            break
        # The gradient is limited at the path's samples and on its raster,
        # the pulse is read between them on its own: lower the limit by what
        # that let through (1 to 2 % the first time), and a little more.
        cap = cap * (max_b1 / peak) * (1.0 - 2e-4)
    else:
        raise RuntimeError(
            f"the pulse still peaks {peak / max_b1 - 1.0:.1e} above its limit "
            "after 6 sweeps"
        )
    if float(gradient) < 0.0:
        swept, played = -swept, -played
    shift = flat / played.abs()  # infinite where the gradient rests
    weight = shaped.abs()
    weighted = torch.where(weight > 0.0, shift * weight, torch.zeros_like(weight))
    mean = float(weighted.sum() / weight.sum())
    if given.is_complex():
        shaped = shaped.to(given.dtype)
    return Verse(shaped, swept, played, shift, mean)


def _played(waveform, dt: float, gamma: float, dtype: torch.dtype) -> torch.Tensor:
    """A design in radians per sample as a pulse in tesla (pypulseqpp,
    ``_play_slr`` with ``designed=True``)."""
    return (torch.as_tensor(waveform) / (2.0 * math.pi * dt * gamma)).to(dtype)


def _pulse_samples(duration: float, dt: float) -> int:
    if not duration > 0.0 or not dt > 0.0:
        raise ValueError("a pulse's duration and raster are positive")
    samples = round(duration / dt)
    if samples < 4:
        raise ValueError("a pulse spans at least four samples of its raster")
    return samples


def gslider(
    flip: float,
    subslices: int,
    subslice: int,
    *,
    duration: float,
    dt: float = 1e-6,
    time_bandwidth: float = 12.0,
    phase: float = math.pi,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A slab pulse with one sub-slice at another phase (gSlider: Setsompop
    et al., MRM 79:141, 2018).

    pypulseqpp's ``design_gslider`` and ``make_gslider_pulse`` (after SigPy's
    ``dz_gslider_b``).  One pulse per sub-slice, combined across
    acquisitions, resolves the slab into ``subslices`` sub-slices.

    Parameters
    ----------
    flip : float
        Flip angle of the slab, in rad; the design is exact for it.
    subslices, subslice : int
        How many sub-slices the slab has, and which one this pulse phases,
        counted from the lowest frequency.
    duration, dt : float
        Length and raster of the pulse, in seconds; an even number of samples.
    time_bandwidth : float
        Of the whole slab.
    phase : float
        Phase of ``subslice`` relative to the rest of the slab, in rad.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla.
    """
    from . import _slr

    waveform = _slr.design_gslider(
        _pulse_samples(duration, dt),
        float(time_bandwidth),
        int(subslices),
        int(subslice),
        flip_angle=float(flip),
        phase=float(phase),
        passband_ripple=float(passband_ripple),
        stopband_ripple=float(stopband_ripple),
        cancel_alpha_phase=bool(cancel_alpha_phase),
    )
    return _played(waveform, dt, gamma, dtype)


def hadamard(
    flip: float,
    order: int,
    row: int,
    *,
    duration: float,
    dt: float = 1e-6,
    time_bandwidth: float = 12.0,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A slab pulse whose sub-bands carry the signs of a row of a Hadamard
    matrix (Souza et al., J Comput Assist Tomogr 12:1026, 1988).

    pypulseqpp's ``design_hadamard`` and ``make_hadamard_pulse`` (after
    SigPy's ``dz_hadamard_b``).  Acquiring every row and combining the images
    resolves the slab into ``order`` sub-slices; row 0 is the plain slab.

    Parameters
    ----------
    flip : float
        Flip angle of the slab, in rad; the design is exact for it.
    order, row : int
        Size of the matrix, a power of two, and the row that signs the
        sub-bands, which are counted from the lowest frequency.
    duration, dt : float
        Length and raster of the pulse, in seconds; an even number of samples.
    time_bandwidth : float
        Of the whole slab.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla.
    """
    from . import _slr

    waveform = _slr.design_hadamard(
        _pulse_samples(duration, dt),
        float(time_bandwidth),
        int(order),
        int(row),
        flip_angle=float(flip),
        passband_ripple=float(passband_ripple),
        stopband_ripple=float(stopband_ripple),
        cancel_alpha_phase=bool(cancel_alpha_phase),
    )
    return _played(waveform, dt, gamma, dtype)


def recursive_slr(
    segments: int,
    *,
    duration: float,
    dt: float = 1e-6,
    time_bandwidth: float = 4.0,
    spin_echo: bool = False,
    refocusing_time_bandwidth: float = 8.0,
    relaxation: float = 0.0,
    use_mz: bool = True,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
):
    """A train of pulses that each excite the same transverse profile from
    magnetisation that does not recover (hyperpolarised nuclei, segmented
    acquisitions).

    pypulseqpp's ``design_recursive_slr`` and ``make_recursive_slr_pulses``
    (after SigPy's ``dz_recursive_rf``).  The flips grow to 90 degrees at the
    last pulse, and with ``use_mz`` each pulse is solved against the
    longitudinal profile the earlier ones left, so that the edges of the
    slice hold across the train too.  Only Mz is carried between pulses: the
    transverse magnetisation is taken to be spoiled.

    Parameters
    ----------
    segments : int
        Pulses in the train.
    duration, dt : float
        Length and raster of each pulse, in seconds.  The SLR core, which
        ``time_bandwidth`` refers to, spans ``duration / 1.75``; a Blackman
        taper fills the rest.
    spin_echo : bool
        Design the train around a refocusing pulse, which is returned too.
    refocusing_time_bandwidth : float
        Of that refocusing pulse.
    relaxation : float
        Longitudinal recovery between pulses, ``1 - exp(-TR / T1)``; ignored
        with ``spin_echo``.

    Returns
    -------
    tensor ``(segments, samples)``, complex, in tesla; with ``spin_echo`` a
    pair of it and the refocusing pulse ``(samples,)``.
    """
    from . import _slr

    if segments < 1:
        raise ValueError("a train has at least one pulse")
    samples = _pulse_samples(duration, dt)
    window = 1.75
    core = min(_slr.RECURSIVE_SAMPLES, max(8, 2 * round(samples / window / 2)))
    pulses, refocusing = _slr.design_recursive_slr(
        int(segments),
        core,
        float(time_bandwidth),
        spin_echo=bool(spin_echo),
        refocusing_tbw=float(refocusing_time_bandwidth),
        window=window,
        cancel_alpha_phase=bool(cancel_alpha_phase),
        relaxation=float(relaxation),
        use_mz=bool(use_mz),
        passband_ripple=float(passband_ripple),
        stopband_ripple=float(stopband_ripple),
    )
    train = torch.stack(
        [
            _played(_slr._resampled(pulses[:, j], samples), dt, gamma, dtype)
            for j in range(segments)
        ]
    )
    if not spin_echo:
        return train
    return train, _played(_slr._resampled(refocusing, samples), dt, gamma, dtype)


# Per-band phases that lower a multiband pulse's peak: pypulseqpp's
# ``_band_phases.py``, whose two tables are transcribed from SigPy's
# ``sigpy.mri.rf.multiband.mb_phs_tab`` (BSD 3-Clause, third_party/SigPy):
# Wong's optimised phases (ISMRM 2012, p. 2209) and Malik's Hermitian ones
# (ISMRM 2015, p. 2398).
# fmt: off
_WONG = {
    3: (0.0, 0.73, 4.602),
    4: (0.0, 3.875, 5.94, 6.197),
    5: (0.0, 3.778, 5.335, 0.872, 0.471),
    6: (0.0, 2.005, 1.674, 5.012, 5.736, 4.123),
    7: (0.0, 3.002, 5.998, 5.909, 2.624, 2.528, 2.44),
    8: (0.0, 1.036, 3.414, 3.778, 3.215, 1.756, 4.555, 2.467),
    9: (0.0, 1.25, 1.783, 3.558, 0.739, 3.319, 1.296, 0.521, 5.332),
    10: (0.0, 4.418, 2.36, 0.677, 2.253, 3.472, 3.04, 3.974, 1.192, 2.51),
    11: (0.0, 5.041, 4.285, 3.001, 5.765, 4.295, 0.056, 4.213, 6.04, 1.078, 2.759),
    12: (0.0, 2.755, 5.491, 4.447, 0.231, 2.499, 3.539, 2.931, 2.759, 5.376, 4.554,
         3.479),
    13: (0.0, 0.603, 0.009, 4.179, 4.361, 4.837, 0.816, 5.995, 4.15, 0.417, 1.52, 4.517,
         1.729),
    14: (0.0, 3.997, 0.83, 5.712, 3.838, 0.084, 1.685, 5.328, 0.237, 0.506, 1.356,
         4.025, 4.483, 4.084),
    15: (0.0, 4.126, 2.266, 0.957, 4.603, 0.815, 3.475, 0.977, 1.449, 1.192, 0.148,
         0.939, 2.531, 3.612, 4.801),
    16: (0.0, 4.359, 3.51, 4.41, 1.75, 3.357, 2.061, 5.948, 3.0, 2.822, 0.627, 2.768,
         3.875, 4.173, 4.224, 5.941),
}

_MALIK = {
    4: (0.0, math.pi, math.pi, 0.0),
    5: (0.0, 0.0, math.pi, 0.0, 0.0),
    6: (1.691, 2.812, 1.157, -1.157, -2.812, -1.691),
    7: (2.582, -0.562, 0.102, 0.0, -0.102, 0.562, -2.582),
    8: (2.112, 0.22, 1.464, 1.992, -1.992, -1.464, -0.22, -2.112),
    9: (0.479, -2.667, -0.646, -0.419, 0.0, 0.419, 0.646, 2.667, -0.479),
    10: (1.683, -2.395, 2.913, 0.304, 0.737, -0.737, -0.304, -2.913, 2.395, -1.683),
    11: (1.405, 0.887, -1.854, 0.07, -1.494, 0.0, 1.494, -0.07, 1.854, -0.887, -1.405),
    12: (1.729, 0.444, 0.722, 2.19, -2.196, 0.984, -0.984, 2.196, -2.19, -0.722, -0.444,
         -1.729),
}
# fmt: on

_BAND_PHASES = {"wong": _WONG, "malik": _MALIK}


def band_phases(bands: int, schedule: str) -> torch.Tensor:
    """One phase per band of a multiband pulse, in rad, lowest frequency
    first (pypulseqpp, ``band_phases``).

    Bands in phase peak together at the pulse's centre, so the peak grows with
    their number.  ``"quadratic"`` is ``3.4 / N`` times the squared distance
    from the centre band (Grissom's closed form), ``"wong"`` a table of
    optimised phases for 3 to 16 bands, ``"malik"`` Hermitian phases for 4 to
    12 bands: opposite bands carry opposite phases, so the modulation of
    symmetric bands is real.
    """
    if schedule == "quadratic":
        position = torch.arange(bands, dtype=torch.float64) - (bands - 1) / 2.0
        return (3.4 / bands) * position**2
    table = _BAND_PHASES.get(schedule)
    if table is None:
        raise ValueError(
            "phases are 'quadratic', 'wong', 'malik' or one value per band, "
            f"not {schedule!r}"
        )
    if bands not in table:
        raise ValueError(
            f"{schedule!r} phases are tabulated for {min(table)} to {max(table)} "
            f"bands, not {bands}"
        )
    return torch.tensor(table[bands], dtype=torch.float64)


def multiband(
    b1,
    dt: float,
    bands: int,
    spacing: float,
    *,
    sideband_power=1.0,
    phases=None,
):
    """One pulse modulated into equally spaced bands (simultaneous
    multi-slice excitation).

    pypulseqpp's ``make_sms_pulse`` (``_rf_pulses.py``): the pulse is
    multiplied by ``sum(weights * exp(2j pi offsets t))`` with ``t`` counted
    from the start of the pulse, at its samples' centres.  The bands include
    0 Hz; for an even count the unpaired band is at a positive frequency.

    Parameters
    ----------
    b1 : tensor ``(samples,)``
        The pulse of one band.
    dt : float
        Its raster, in seconds.
    bands : int
        Number of bands, the one on resonance included.
    spacing : float
        Between neighbouring bands, in Hz: the slices' distance times
        ``gamma`` times the selection gradient.
    sideband_power : float or one per band
        Power relative to the band on resonance; amplitudes are its square
        roots.
    phases : ``"quadratic"``, ``"wong"``, ``"malik"``, one value per band, or None
        Phase of each band in rad, lowest frequency first, or a schedule that
        lowers the peak (`band_phases`); in phase by default.

    Returns
    -------
    pulse : tensor ``(samples,)``, complex
    offsets : tensor ``(bands,)``, in Hz
    weights : tensor ``(bands,)``, complex
    """
    pulse = torch.as_tensor(b1)
    kind = pulse.dtype if pulse.is_complex() else torch.complex128
    pulse = pulse.to(kind)
    bands = int(bands)
    if bands < 1:
        raise ValueError("a pulse has at least one band")
    if not spacing > 0.0 and bands > 1:
        raise ValueError("bands are a positive spacing apart")
    real = pulse.real.dtype
    # An even count cannot be symmetric and include zero: the unmatched band
    # goes to the positive side.
    offsets = torch.arange(-((bands - 1) // 2), bands // 2 + 1, dtype=real) * spacing
    if isinstance(sideband_power, int | float):
        powers = torch.full((bands,), float(sideband_power), dtype=real)
        powers[(bands - 1) // 2] = 1.0
    else:
        powers = torch.as_tensor(sideband_power, dtype=real)
        if powers.shape != (bands,):
            raise ValueError("the sidebands' power is one number, or one per band")
    if not bool(torch.isfinite(powers).all()) or bool((powers < 0).any()):
        raise ValueError("the bands' powers are finite and not negative")
    if phases is None:
        phase = torch.zeros(bands, dtype=real)
    elif isinstance(phases, str):
        phase = band_phases(bands, phases).to(real)
    else:
        phase = torch.as_tensor(phases, dtype=real)
        if phase.shape != (bands,):
            raise ValueError("phases are a schedule's name or one value per band")
    weights = torch.polar(powers.sqrt(), phase)
    time = (torch.arange(len(pulse), dtype=real) + 0.5) * dt
    turns = torch.polar(
        torch.ones((), dtype=real), 2.0 * math.pi * offsets[:, None] * time
    )
    return pulse * (weights[:, None] * turns).sum(dim=0), offsets, weights


def _adiabatic_amplitude(envelope, sweep, phase, index: int, dt: float, adiabaticity):
    """The scale of the envelope, in Hz, that meets ``adiabaticity`` where the
    sweep crosses zero near ``index``, and the phase there (pypulseqpp,
    ``_adiabatic_amplitude``; PyPulseq, ``make_adiabatic_pulse``).  A crossing
    on a sample takes the sweep's rate across it; one between two samples is
    bracketed and interpolated."""
    if float(sweep[index]) == 0.0:
        rate = abs(float(sweep[index + 1] - sweep[index - 1])) / (2.0 * dt)
        there = abs(complex(envelope[index]))
        phase_there = float(phase[index])
    else:
        step = 1 if float(sweep[index] * sweep[index + 1]) < 0.0 else -1
        a, b = float(sweep[index]), float(sweep[index + step])
        there = abs(
            complex(envelope[index]) * b - complex(envelope[index + step]) * a
        ) / abs(b - a)
        phase_there = (float(phase[index]) * b - float(phase[index + step]) * a) / (
            b - a
        )
        rate = abs(a - b) / dt
    return math.sqrt(rate * adiabaticity) / (2.0 * math.pi * there), phase_there


def adiabatic(
    kind: str,
    *,
    duration: float,
    dt: float = 1e-6,
    adiabaticity: float = 4.0,
    bandwidth: float = 40e3,
    beta: float | None = None,
    mu: float = 4.9,
    n_fac: int | None = None,
    flip: float = math.pi / 2.0,
    kappa: float = math.atan(20.0),
    gradient_modulation: float = 0.9,
    gradient_order: int = 4,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
):
    """An adiabatic pulse: a frequency sweep under an envelope, whose effect
    does not depend on B1 above a threshold.

    pypulseqpp's ``make_adiabatic_pulse`` (``_adiabatic.py``), whose
    hyperbolic-secant and WURST pulses are PyPulseq's and whose BIR-4 and
    GOIA-WURST follow SigPy's ``sigpy.mri.rf.adiabatic``.  The amplitude
    where the sweep crosses resonance is set by
    ``(gamma B1)^2 = adiabaticity * |d omega / dt|`` in rad/s.

    Parameters
    ----------
    kind : ``"hypsec"``, ``"wurst"``, ``"bir4"`` or ``"goia_wurst"``
        Hyperbolic-secant inversion (Baum, Tycko and Pines, 1985); WURST
        inversion, a uniform sweep under a smoothly truncated envelope (Kupce
        and Freeman, 1995); B1-insensitive rotation by ``flip``, which
        selects nothing (Staewen et al., 1990); slice-selective inversion
        whose gradient is modulated with the sweep (Andronesi et al., 2010).
    duration, dt : float
        Length and raster, in seconds.  The design has a multiple of four
        samples; the rest is zeros at both ends.
    adiabaticity : float
        Margin of the amplitude over the adiabatic condition.
    bandwidth : float
        Of the sweep, in Hz (not for ``"hypsec"``, whose sweep is
        ``mu * beta / pi``).
    beta : float, optional
        ``"hypsec"``: envelope parameter, in 1/s (800).  ``"bir4"``: how
        sharply the envelope's tanh turns (10).
    mu : float
        ``"hypsec"``: amplitude of the sweep, in units of ``beta``.
    n_fac : int, optional
        Power of the WURST envelope (40; 16 for ``"goia_wurst"``).
    flip, kappa : float
        ``"bir4"``: the rotation, in rad, and the sweep's tangent parameter.
    gradient_modulation, gradient_order : float, int
        ``"goia_wurst"``: how deep the gradient dips at the pulse's centre
        (0.9 leaves a tenth) and the power of its shape.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla.  For ``"goia_wurst"`` a pair of
    it and the gradient at the pulse's samples as a fraction of its peak,
    which is the bandwidth over ``gamma`` times the slice thickness.
    """
    if kind not in ("hypsec", "wurst", "bir4", "goia_wurst"):
        raise ValueError(
            "an adiabatic pulse is 'hypsec', 'wurst', 'bir4' or 'goia_wurst', "
            f"not {kind!r}"
        )
    if not (duration > 0.0 and dt > 0.0 and adiabaticity > 0.0):
        raise ValueError("duration, raster and adiabaticity are positive")
    raw = round(duration / dt)
    n = raw // 4 * 4
    if n < 8:
        raise ValueError("an adiabatic pulse holds at least eight samples")
    real = torch.float64
    count = torch.arange(n, dtype=real)
    modulation = None
    if kind == "hypsec":
        rate = 800.0 if beta is None else float(beta)
        if not (rate > 0.0 and mu > 0.0):
            raise ValueError("beta and mu are positive")
        t = torch.arange(-(n // 2), n // 2, dtype=real) / n * duration
        envelope = 1.0 / torch.cosh(rate * t)
        sweep = -mu * rate * torch.tanh(rate * t)
        crossing = int(sweep.abs().argmin())
    elif kind == "wurst":
        power = 40 if n_fac is None else n_fac
        if not (bandwidth > 0.0 and power > 0):
            raise ValueError("the bandwidth and n_fac are positive")
        t = count * duration / n
        envelope = 1.0 - torch.cos(math.pi * t / duration).abs() ** power
        sweep = torch.linspace(-bandwidth / 2, bandwidth / 2, n, dtype=real)
        sweep = sweep * 2.0 * math.pi
        crossing = int(sweep.abs().argmin())
    elif kind == "bir4":
        turn = 10.0 if beta is None else float(beta)
        t = count / n
        q1, q2, q3 = n // 4, n // 2, 3 * n // 4
        envelope = torch.cat(
            [
                torch.tanh(turn * (1 - 4 * t[:q1])),
                torch.tanh(turn * (4 * t[q1:q2] - 1)),
                torch.tanh(turn * (3 - 4 * t[q2:q3])),
                torch.tanh(turn * (4 * t[q3:] - 3)),
            ]
        ).to(torch.complex128)
        envelope[q1:q3] *= complex(
            math.cos(math.pi + flip / 2), math.sin(math.pi + flip / 2)
        )
        sweep = (math.pi * bandwidth / math.tan(kappa)) * torch.cat(
            [
                torch.tan(kappa * 4 * t[:q1]),
                torch.tan(kappa * (4 * t[q1:q2] - 2)),
                torch.tan(kappa * (4 * t[q2:q3] - 2)),
                torch.tan(kappa * (4 * t[q3:] - 4)),
            ]
        )
        crossing = n // 2
    else:
        power = 16 if n_fac is None else n_fac
        t = count * duration / n
        s = torch.sin(math.pi / 2 * (2 * t / duration - 1)).abs()
        envelope = 1.0 - s**power
        modulation = (
            1.0 - gradient_modulation
        ) + gradient_modulation * s**gradient_order
        sweep = torch.cumsum(envelope**2 / modulation, 0) * duration / n
        sweep = modulation * (sweep - sweep[n // 2 + 1])
        sweep = sweep / sweep.abs().max() * bandwidth / 2 * 2.0 * math.pi
        crossing = n // 4 + int(sweep[n // 4 : 3 * n // 4].abs().argmin())
    phase = torch.cumsum(sweep, 0) * dt
    scale, phase_there = _adiabatic_amplitude(
        envelope, sweep, phase, crossing, dt, adiabaticity
    )
    signal = scale * envelope * torch.polar(torch.ones_like(phase), phase - phase_there)
    pad = raw - n
    pulse = torch.nn.functional.pad(signal, (pad // 2, pad - pad // 2)) / gamma
    if modulation is None:
        return pulse.to(dtype)
    return pulse.to(dtype), torch.nn.functional.pad(
        modulation, (pad // 2, pad - pad // 2), value=1.0
    )


def half_passages(
    duration: float,
    *,
    dt: float = 10e-6,
    adiabaticity: float = 8.0,
    kind: str = "hypsec",
    beta: float | None = None,
    mu: float = 4.9,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
):
    """A pair of adiabatic half passages (pypulseqpp, ``make_half_passages``).

    ``down`` is the first half of an adiabatic sweep, from far off resonance
    to resonance: it turns magnetisation along ``+z`` into the transverse
    plane above the adiabatic threshold.  ``up`` is its time-reversed complex
    conjugate, which turns it back.  The default adiabaticity is twice an
    inversion's, since a half passage covers half the sweep.

    Returns
    -------
    down, up : tensors ``(samples,)``, complex, in tesla.
    """
    if kind not in ("hypsec", "wurst"):
        raise ValueError("half passages are cut from a 'hypsec' or 'wurst' sweep")
    full = adiabatic(
        kind,
        duration=2.0 * duration,
        dt=dt,
        adiabaticity=adiabaticity,
        beta=beta,
        mu=mu,
        gamma=gamma,
        dtype=dtype,
    )
    sweep = full[: len(full) // 2]
    return sweep, sweep.flip(0).conj().resolve_conj()


#: Filter samples per period of ``centre + width`` in Hz, the highest
#: frequency a B1-selective design carries (pypulseqpp, ``_b1_pulses.py``).
_SAMPLES_PER_PERIOD = 32


def b1_selective(
    flip: float,
    amplitude: float,
    *,
    center: float = 1.0,
    width: float = 0.2,
    time_bandwidth: float = 4.0,
    kind: str = "st",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    split_and_reflect: bool = True,
    dt: float = 1e-6,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A pulse that excites a band of B1 amplitudes, with no gradient
    (Grissom, Cao and Does, J Magn Reson 242:189, 2014).

    pypulseqpp's ``make_b1_selective_pulse`` (``_b1_pulses.py``,
    ``design_b1_selective`` in ``_slr.py``; after SigPy's
    ``sigpy.mri.rf.b1sel``).  The pulse has a constant amplitude and a
    modulated frequency: in the frame tilted onto the RF field the local B1
    is the resonance frequency and the frequency modulation is the drive, as
    position and RF are under a gradient.

    Parameters
    ----------
    flip : float
        Flip angle inside the band, in rad.
    amplitude : float
        Nominal B1 of the transmitter, in tesla: the pulse's amplitude.
    center, width : float
        Centre and width of the selected band, as fractions of ``amplitude``.
    time_bandwidth, kind, passband_ripple, stopband_ripple
        Of the selecting filter, as in `slr`.
    split_and_reflect : bool
        Split the sweep and reflect it about the pulse's centre, which keeps
        the selection at large flips.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla; about
    ``2 * time_bandwidth / (width * amplitude * gamma)`` seconds long.
    """
    from . import _slr

    return _b1_selective(
        lambda n, d1, d2: _slr._least_squares(n, time_bandwidth, d1, d2),
        flip,
        amplitude,
        center,
        width,
        time_bandwidth,
        kind,
        passband_ripple,
        stopband_ripple,
        split_and_reflect,
        dt,
        gamma,
        dtype,
    )


def _b1_selective(
    beta_of,
    flip,
    amplitude,
    center,
    width,
    time_bandwidth,
    kind,
    passband_ripple,
    stopband_ripple,
    split_and_reflect,
    dt,
    gamma,
    dtype,
) -> torch.Tensor:
    """pypulseqpp's ``_b1_selective`` (``src/pypulseqpp/_b1_pulses.py``): the
    B1-selective pulse of the filter ``beta_of(n, d1, d2)``, designed on a
    coarse step and its sweep interpolated onto ``dt``."""
    import numpy as np

    from . import _slr

    if not 0.0 < width < 2.0 * center:
        raise ValueError(
            "the band has a positive width and stays above zero B1: "
            "center > width / 2"
        )
    peak = amplitude * gamma
    centre_hz, width_hz = center * peak, width * peak
    step = dt * max(
        1, math.floor(1.0 / (_SAMPLES_PER_PERIOD * (centre_hz + width_hz)) / dt)
    )
    n = 2 * math.ceil(time_bandwidth / width_hz / step / 2)
    _, d1, d2 = _slr._calc_ripples(kind, passband_ripple, stopband_ripple)
    signs, sweep = _slr.design_b1_selective(
        flip * beta_of(n, d1, d2),
        step,
        centre_hz,
        split_and_reflect=split_and_reflect,
    )
    total = signs.size * step
    times = (np.arange(round(total / dt)) + 0.5) * dt
    sweep = np.interp(times, (np.arange(signs.size) + 0.5) * step, sweep)
    reversed_ = (times < total / 4) | (times >= 3 * total / 4)
    signal = (
        amplitude
        * np.where(reversed_, -1.0, 1.0)
        * np.exp(2j * np.pi * np.cumsum(sweep) * dt)
    )
    return torch.as_tensor(signal).to(dtype)


def b1_gslider(
    flip: float,
    amplitude: float,
    subslices: int,
    subslice: int,
    *,
    subslice_phase: float = math.pi,
    center: float = 1.0,
    width: float = 0.5,
    time_bandwidth: float = 12.0,
    kind: str = "st",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    split_and_reflect: bool = True,
    dt: float = 1e-6,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A B1-selective pulse whose band of B1 is split into ``subslices``
    sub-bands, counted from the lowest B1, with ``subslice`` excited at
    ``subslice_phase`` relative to the rest: gSlider encoding along B1.

    pypulseqpp's ``_b1_gslider_pulse`` (``src/pypulseqpp/_b1_pulses.py``),
    the ``selection='b1'`` form of its ``make_gslider_pulse``: the filter of
    :func:`gslider` played as the sweep of :func:`b1_selective`, whose other
    parameters are the same.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla.
    """
    from . import _slr

    count = int(subslices)
    if count < 1 or not 0 <= subslice < count:
        raise ValueError(f"the sub-slice lies in [0, {count}), not {subslice}")

    def beta_of(n, d1, d2):
        ftw = _slr._check_slab(n, time_bandwidth, d1, d2, count)
        # Along B1 the design's band order runs from the lowest B1.
        return _slr._gslider_beta(
            n, time_bandwidth, count, subslice, d1, d2, ftw, subslice_phase
        )

    return _b1_selective(
        beta_of,
        flip,
        amplitude,
        center,
        width,
        time_bandwidth,
        kind,
        passband_ripple,
        stopband_ripple,
        split_and_reflect,
        dt,
        gamma,
        dtype,
    )


def b1_hadamard(
    flip: float,
    amplitude: float,
    order: int,
    row: int,
    *,
    center: float = 1.0,
    width: float = 1.0,
    time_bandwidth: float = 16.0,
    kind: str = "st",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    split_and_reflect: bool = True,
    dt: float = 1e-6,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A B1-selective pulse whose sub-bands of B1, counted from the lowest,
    are signed by a row of the Hadamard matrix of ``order``; row 0 is the
    plain band.

    pypulseqpp's ``_b1_hadamard_pulse`` (``src/pypulseqpp/_b1_pulses.py``),
    the ``selection='b1'`` form of its ``make_hadamard_pulse``: the filter of
    :func:`hadamard` played as the sweep of :func:`b1_selective`, whose other
    parameters are the same.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla.
    """
    from . import _slr

    if order < 1 or order & (order - 1):
        raise ValueError(f"the order is a power of two, not {order}")
    if not 0 <= row < order:
        raise ValueError(f"the row lies in [0, {order}), not {row}")

    def beta_of(n, d1, d2):
        ftw = _slr._check_slab(n, time_bandwidth, d1, d2, order)
        return _slr._hadamard_beta(
            n, time_bandwidth, _slr._hadamard(order)[row], d1, d2, ftw
        )

    return _b1_selective(
        beta_of,
        flip,
        amplitude,
        center,
        width,
        time_bandwidth,
        kind,
        passband_ripple,
        stopband_ripple,
        split_and_reflect,
        dt,
        gamma,
        dtype,
    )


def bloch_siegert(
    amplitude: float,
    duration: float,
    *,
    k: float = 42.0,
    frequency_sign: int = 1,
    dt: float = 1e-6,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """An adiabatic Bloch-Siegert encoding pulse (Khalighi, Rutt and Kerr,
    MRM 70:829, 2013).

    pypulseqpp's ``make_bloch_siegert_pulse`` (after SigPy's
    ``bloch_siegert_fm``): constant amplitude, the frequency swept towards
    resonance and away again.  It leaves the longitudinal magnetisation and
    gives the transverse one a phase that grows with the square of B1; two
    acquisitions with opposite ``frequency_sign`` map B1 from their phase
    difference.

    Parameters
    ----------
    amplitude : float
        B1 of the pulse, in tesla.
    duration : float
        In seconds; rounded to an even number of samples.
    k : float
        Sweep parameter: larger values keep the pulse further off resonance.

    Returns
    -------
    tensor ``(samples,)``, complex, in tesla.
    """
    peak = amplitude * gamma
    rate = 2.0 * math.pi * peak
    n = 2 * round(duration / dt / 2)
    t = (torch.arange(n // 2, dtype=torch.float64) + 0.5) * dt
    reach = rate / k * t
    if n < 2 or float(reach[-1]) >= 1.0:
        raise ValueError(
            "the sweep reaches resonance within the pulse: raise k, or shorten "
            "the pulse or lower its amplitude"
        )
    sweep = rate / torch.sqrt((1.0 - reach) ** -2 - 1.0)
    sweep = torch.cat([sweep, sweep.flip(0)])
    sign = (frequency_sign > 0) - (frequency_sign < 0)
    phase = sign * torch.cumsum(sweep, 0) * dt
    return (amplitude * torch.polar(torch.ones_like(phase), phase)).to(dtype)


class SpectralSpatial(NamedTuple):
    """What :func:`spectral_spatial` returns."""

    #: The pulse ``(samples,)``, in tesla, on its raster.
    b1: torch.Tensor
    #: The gradient at each sample of the pulse, in T/m: lobes of alternating
    #: sign, read at the middle of each sample.
    gradient: torch.Tensor
    #: The same gradient as corner points: times in seconds from the pulse's
    #: start, and the amplitude at each, in T/m.
    times: torch.Tensor
    amplitudes: torch.Tensor
    #: Area in T s/m of the lobe that must follow to rephase the slice: one
    #: lobe's area when an odd number of lobes follows the pulse's centre,
    #: otherwise 0.
    rephase_area: float


def spectral_spatial(
    flip: float,
    thickness: float,
    spectral_bandwidth: float,
    *,
    max_grad: float,
    max_slew: float,
    spatial_time_bandwidth: float = 4.0,
    spectral_time_bandwidth: float = 3.0,
    subpulses: int = 10,
    timing_thickness: float | None = None,
    dt: float = 1e-6,
    grad_dt: float = 10e-6,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> SpectralSpatial:
    """A spectral-spatial pulse on an alternating slice gradient.

    pypulseqpp's ``make_spsp_pulse`` (``src/pypulseqpp/_rf_pulses.py``), in
    tesla and T/m instead of Pulseq events: a train of slice-selective
    subpulses, one per gradient lobe, weighted by a spectral envelope, so
    that a slice is excited only within ``spectral_bandwidth`` around the
    carrier (water and not fat, or one metabolite).  The subpulses and the
    envelope are small-tip SLR designs; each subpulse is played over its
    whole lobe, ramps included, by VERSE; the pulse's area is the flip.

    Parameters
    ----------
    flip : float
        Flip angle at the centre of the slice and of the band, in radians.
    thickness : float
        Slice thickness, in metres.
    spectral_bandwidth : float
        Width of the excited band, in Hz.  The pulse lasts
        ``spectral_time_bandwidth / spectral_bandwidth``.
    max_grad, max_slew : float
        Limits of the slice gradient, in T/m and T/m/s.
    spatial_time_bandwidth, spectral_time_bandwidth : float
        Time-bandwidth products of each subpulse and of the envelope.
    subpulses : int
        Number of subpulses, at least 8 (the envelope is an SLR design),
        rounded up to even.
    timing_thickness : float, optional
        Thickness the ramps are timed for; with it, every slice at least
        that thick gets the same pulse and timing, and only the gradient's
        amplitude changes.
    dt, grad_dt : float
        Rasters of the pulse and of the gradient's corner points, in seconds.

    A carrier away from the band's centre is the caller's: multiply the pulse
    by ``exp(2j pi f t)``.
    """
    from . import _slr

    if thickness <= 0 or spectral_bandwidth <= 0:
        raise ValueError("the thickness and the spectral bandwidth are positive")
    if subpulses % 2:
        subpulses += 1
    if subpulses < 8:
        # pypulseqpp asks for 4, and its envelope's design then refuses under 8.
        raise ValueError("a spectral-spatial pulse has at least 8 subpulses")
    slew = gamma * max_slew  # in Hz/m/s, as in pypulseqpp
    total = spectral_time_bandwidth / spectral_bandwidth
    lobe = round(total / (subpulses * grad_dt)) * grad_dt
    if lobe < 8 * grad_dt:
        raise ValueError(
            "the spectral bandwidth is too large for this number of subpulses"
        )
    # The subpulse is VERSEd over the whole lobe, ramps included, so the slab
    # it selects is tbw over the lobe's area, amplitude times (lobe - r) for
    # ramps r.  Each ramp takes a tenth of the lobe, or as much more as the
    # slew needs: the amplitude tbw / ((lobe - r) th) is reached at the slew
    # limit S when r (lobe - r) is tbw / (th S), and the shorter root keeps
    # the flat top longest.
    designed = (
        thickness if timing_thickness is None else min(timing_thickness, thickness)
    )
    selectivity = spatial_time_bandwidth / (designed * slew)
    discriminant = lobe**2 - 4.0 * selectivity
    if discriminant < 0.0:
        raise ValueError(
            "the ramps of the slice gradient exceed max_slew: the slab is too "
            "thin for subpulses this short at this slew rate"
        )
    shortest = (lobe - math.sqrt(discriminant)) / 2.0
    ramp = grad_dt * max(
        1, round(0.1 * lobe / grad_dt), math.ceil(shortest / grad_dt - 1e-9)
    )
    flat = lobe - 2.0 * ramp
    if flat < 8 * dt:
        raise ValueError("the lobes leave fewer than 8 samples of the pulse")
    amplitude = spatial_time_bandwidth / ((flat + ramp) * thickness)  # Hz/m
    if amplitude > gamma * max_grad:
        raise ValueError("the slice gradient exceeds max_grad")
    if amplitude / ramp > slew * (1.0 + 1e-9):
        raise ValueError("the ramps of the slice gradient exceed max_slew")

    # The spatial pulse on the flat top, then onto the whole lobe.
    on_flat = slr(
        1.0, duration=flat, dt=dt, time_bandwidth=spatial_time_bandwidth, kind="st"
    )
    count = round(lobe / dt)
    middle = (torch.arange(count, dtype=torch.float64) + 0.5) * dt
    knots = torch.tensor([0.0, ramp, ramp + flat, lobe], dtype=torch.float64)
    levels = torch.tensor([0.0, amplitude, amplitude, 0.0], dtype=torch.float64)
    one_lobe = _interp(levels[:, None], knots, middle)[:, 0]
    spatial = verse(on_flat, one_lobe, dt=dt)
    spectral = torch.as_tensor(
        _slr.design_slr(
            subpulses, spectral_time_bandwidth, pulse_type="st", filter_type="ls"
        )
    )
    shape = torch.empty(subpulses * count, dtype=torch.complex128)
    played = torch.empty(subpulses * count, dtype=torch.float64)
    times, amplitudes = [0.0], [0.0]
    for index in range(subpulses):
        start = index * count
        subpulse = spatial if index % 2 == 0 else spatial.flip(0)
        shape[start : start + count] = spectral[index] * subpulse
        sign = 1.0 if index % 2 == 0 else -1.0
        played[start : start + count] = sign * one_lobe
        begin = index * lobe
        times += [begin + ramp, begin + ramp + flat, begin + lobe]
        amplitudes += [sign * amplitude, sign * amplitude, 0.0]
    # The area is the flip, as pypulseqpp's make_arbitrary_rf scales it.
    shape = shape * (flip / (2.0 * math.pi * float(shape.sum().abs()) * dt * gamma))
    area = amplitude * (flat + ramp) / gamma
    return SpectralSpatial(
        shape.to(dtype),
        played / gamma,
        torch.tensor(times, dtype=torch.float64),
        torch.tensor(amplitudes, dtype=torch.float64) / gamma,
        area if (subpulses // 2) % 2 else 0.0,
    )


def selective_2d(
    flip: float,
    gradient,
    dt: float,
    *,
    fov: float,
    matrix: int,
    selective_size=None,
    target=None,
    active=None,
    maps=None,
    off_resonance=None,
    magnitude_only: bool = False,
    regularization: float = 0.0,
    gamma: float = GAMMA,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """A small-tip pulse that excites a 2-D pattern, on a gradient you give.

    The design of pypulseqpp's ``make_2d_selective_pulse``
    (``src/pypulseqpp/_rf_pulses.py``, with ``_selective_target`` and
    ``_small_tip_weights``) without its spiral: the pulse is the Fourier
    transform of the pattern read along the excitation k-space of
    ``gradient``, weighted by the length of each step.  Excitation k-space at
    a sample is the gradient moment still to come.  Three things differ from
    pypulseqpp 0.0.111, each of which was a fault there for patterns off the
    centre or gradients that move far in one sample: the sign of the
    transform (its pattern came out mirrored through the centre), the moment
    is counted from the middle of each sample (not from its start), and the
    scale is set through the simulator at the centre of the target (not by
    the pulse's area, which is the flip at the centre of the field of view).
    pypulseqpp does the same since its pull request 319.

    Parameters
    ----------
    flip : float
        The nominal flip, in radians: the one at the centre of the target,
        as the nominal flip of a slice-selective pulse is the one at the
        centre of the slice.  For the disc that is its centre; for a
        ``target``, the points farthest from its half-maximum contour (their
        mean, if several), where the pattern's own value is reached times
        ``flip``.  Elsewhere in the pattern the flip ripples about it.  With
        ``maps``, ``off_resonance``, ``magnitude_only`` or a
        ``regularization`` the pulse is instead fitted to ``flip`` times the
        pattern by least squares (:func:`small_tip`).
    gradient : tensor ``(samples, 2)``
        The gradient the pulse is played under, in T/m, on the raster ``dt``:
        a spiral from :func:`traj_to_grad`, usually followed by its retrace
        (``-g.flip(0)``) so that the trajectory closes and nothing is left to
        rephase.
    dt : float
        Raster of the gradient and of the pulse, in seconds.
    fov, matrix
        The pattern's grid: ``matrix`` points a side over ``fov`` metres.
    selective_size : float or pair, optional
        Diameters, in metres, of the ellipse to excite: half the field of
        view by default.
    target : tensor ``(matrix, matrix)``, optional
        Any pattern instead, complex or real, anywhere in the field of
        view.
    active : boolean tensor ``(samples,)``, optional
        Where the pulse may play: everywhere by default; false over a retrace.
    maps : complex tensor ``(channels, matrix, matrix)``, optional
        What each transmit channel reaches at each point of the grid, 1 being
        the nominal field: one waveform per channel is then designed.
    off_resonance : tensor ``(matrix, matrix)``, in Hz, optional
    magnitude_only : bool
        Leave the phase of the pattern free.
    regularization : float
        Weight of the pulse's power against the error.

        Any of these four turns the design into least squares against the
        simulated response, :func:`small_tip`, as in pypulseqpp
        (``_selective_waveforms`` in ``src/pypulseqpp/_ptx.py``).  Without
        them the pulse is the closed formula: ten times faster, a little
        less exact.

    Returns
    -------
    tensor ``(samples,)``, or ``(channels, samples)`` with ``maps``, in tesla
    """
    played = torch.as_tensor(gradient, dtype=torch.float64)
    if played.ndim != 2 or played.shape[1] != 2:
        raise ValueError("the gradient of a 2-D pulse is (samples, 2)")
    count = int(matrix)
    if fov <= 0 or count < 2:
        raise ValueError("the field of view is positive and the matrix at least 2")
    # Excitation k-space at a sample is the gradient moment still to come,
    # which is what puts the final phase in the right place.  Pulse and
    # gradient play through the sample together, so it is the moment from the
    # sample's middle: half of its own gradient, and all that follows.
    # (pypulseqpp 0.0.111 counts the whole sample, half a sample early,
    # which blurs the pattern where the gradient moves far in one sample.)
    after = -(gamma * played).flip(0).cumsum(0).flip(0) * dt
    kspace = after + 0.5 * gamma * played * dt
    axis = (torch.arange(count, dtype=torch.float64) - (count - 1) / 2.0) * (
        fov / count
    )
    coordinates = torch.stack(
        [a.reshape(-1) for a in torch.meshgrid(axis, axis, indexing="ij")], dim=1
    )
    if target is not None:
        wanted = torch.as_tensor(target).to(torch.complex128)
        if wanted.shape != (count, count):
            raise ValueError(
                f"a target of shape {tuple(wanted.shape)} on a matrix of {count}"
            )
        wanted = wanted.reshape(-1)
    else:
        if selective_size is None:
            selective_size = (0.5 * fov, 0.5 * fov)
        elif isinstance(selective_size, int | float):
            selective_size = (float(selective_size),) * 2
        if len(selective_size) != 2:
            raise ValueError("selective_size is one diameter or two")
        radius_squared = torch.zeros(len(coordinates), dtype=torch.float64)
        for dim, diameter in enumerate(selective_size):
            if not 0 < diameter <= fov:
                raise ValueError("each diameter lies in (0, fov]")
            radius_squared += (coordinates[:, dim] / (0.5 * diameter)) ** 2
        wanted = (radius_squared <= 1.0).to(torch.complex128)

    if (
        maps is not None
        or off_resonance is not None
        or magnitude_only
        or regularization
    ):
        fields = detuning = None
        if maps is not None:
            fields = torch.as_tensor(maps)
            if fields.ndim != 3 or fields.shape[1:] != (count, count):
                raise ValueError(f"maps are (channels, {count}, {count})")
            fields = fields.reshape(fields.shape[0], -1)
        if off_resonance is not None:
            detuning = torch.as_tensor(off_resonance)
            if detuning.shape != (count, count):
                raise ValueError(f"off_resonance is ({count}, {count})")
            detuning = detuning.reshape(-1)
        # mr.spinors plays protons: another nucleus is the same design on a
        # gradient and a pulse scaled by the ratio.
        ratio = gamma / GAMMA
        flat = torch.zeros((len(played), 1), dtype=torch.float64)
        b1 = small_tip(
            flip * wanted,
            torch.cat([played * ratio, flat], dim=1),
            dt,
            torch.cat([coordinates, coordinates.new_zeros((len(coordinates), 1))], 1),
            maps=fields,
            off_resonance=detuning,
            active=active,
            regularization=regularization,
            magnitude_only=magnitude_only,
            dtype=dtype,
        )
        return b1 / ratio

    weights = torch.empty(len(kspace), dtype=torch.complex128)
    # Bound the temporary to about 64 MiB however long the trajectory runs.
    chunk = max(1, int(4_000_000 / max(1, len(coordinates))))
    for start in range(0, len(kspace), chunk):
        phase = coordinates @ kspace[start : start + chunk].T
        # The sign is the one under which mr.spinors, which turns right-handed
        # about (b1, gradient . position), excites the pattern where it is
        # asked for.  pypulseqpp 0.0.111 has the other sign, and its own
        # simulator (sim_bloch, right-handed too) then shows the pattern
        # mirrored through the centre.
        weights[start : start + chunk] = (
            wanted @ torch.exp(2j * math.pi * phase) / len(wanted)
        )
    if bool(torch.allclose(weights, torch.zeros_like(weights))):
        raise ValueError("the target has no response on this trajectory")
    # Each sample stands for the stretch of k-space crossed while it plays.
    weights = weights * torch.linalg.vector_norm(gamma * played * dt, dim=1)
    if active is not None:
        on = torch.as_tensor(active, dtype=torch.bool)
        if on.shape != (len(kspace),):
            raise ValueError("active marks every sample of the gradient")
        weights = torch.where(on, weights, torch.zeros_like(weights))
    size = float(weights.abs().sum())
    if not size > 0.0:
        raise ValueError("the pulse is zero wherever it may play")
    # The flip asked for is the one at the centre of the target, as the
    # nominal flip of a slice-selective pulse is the one at the centre of the
    # slice (pypulseqpp's _response_scale): the small-tip response of the
    # shape there, which is the simulator played on it at a tiny flip, is
    # brought to the pattern's value.  (The pulse's area would give the flip
    # at the centre of the field of view, which a target need not cover.)
    from ._pulse import spinors

    values, places = _flip_reference(wanted, coordinates, target, count)

    ratio = gamma / GAMMA  # mr.spinors plays protons
    tiny = 1e-4 / size
    flat = torch.zeros((len(played), 1), dtype=torch.float64)
    a, b = spinors(
        weights * (tiny / (2.0 * math.pi * GAMMA * dt)),
        dt,
        gradient=torch.cat([played * ratio, flat], dim=1),
        positions=torch.cat([places, places.new_zeros((len(places), 1))], 1),
    )
    # A real pulse of flip t leaves Mxy = -i t.
    reached = float((-2.0j * (a * b).conj() / tiny / values).real.mean())
    if not reached > 0.0:
        raise ValueError("the target has no response on this trajectory")
    return (flip / reached * weights / (2.0 * math.pi * gamma * dt)).to(dtype)


def _flip_reference(wanted, coordinates, target, count):
    """The pattern's values and the places where its flip is the nominal one.

    pypulseqpp's ``_flip_reference`` (``src/pypulseqpp/_rf_pulses.py``): a
    disc has its centre; a target has the points farthest from its edge, its
    half-maximum contour, which is the centre of a disc or a rectangle and
    lies inside an L or a ring, whose centroids need not.  The border of the
    grid counts as an edge, for a target that reaches it.  The distance is
    SciPy's ``distance_transform_edt`` there; here every point inside is
    measured against every point outside, which is as exact."""
    if target is None:
        return (
            torch.ones(1, dtype=torch.complex128),
            torch.zeros((1, 2), dtype=torch.float64),
        )
    magnitude = wanted.abs().reshape(count, count)
    padded = torch.zeros((count + 2, count + 2), dtype=torch.bool)
    padded[1:-1, 1:-1] = magnitude >= 0.5 * magnitude.max()
    inside, outside = padded.nonzero(), (~padded).nonzero()
    depth = torch.empty(len(inside), dtype=torch.int64)
    chunk = max(1, 4_000_000 // len(outside))
    for start in range(0, len(inside), chunk):
        apart = inside[start : start + chunk, None, :] - outside[None, :, :]
        depth[start : start + chunk] = apart.pow(2).sum(dim=2).min(dim=1).values
    deepest = inside[depth == depth.max()] - 1
    chosen = deepest[:, 0] * count + deepest[:, 1]
    return wanted[chosen], coordinates[chosen]
