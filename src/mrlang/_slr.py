"""Shinnar-Le Roux pulse design.

Copied from pypulseqpp, ``src/pypulseqpp/_slr.py`` and ``_rf_pulses.py``
(MIT), which derive the filter design, the SLR transforms, root flipping and
Leja ordering from SigPy's ``sigpy.mri.rf.slr`` and ``sigpy.util.leja``
(Copyright (c) 2016, Frank Ong and The Regents of the University of
California; BSD 3-Clause, ``third_party/SigPy``) and through SigPy from
Pauly's ``rf_tools``.  The exhaustive root-flip search is compiled
(``runtime/design/slr.h``, from pypulseqpp's ``src/cpp/bindings/slr.cpp``).

pypulseqpp calls SciPy for the filters.  mrlang does not depend on SciPy, so
the least-squares filter is SciPy's ``signal.firls`` written out
(``_firls_odd``; BSD 3-Clause, ``third_party/SciPy``), and the equiripple
filters (``"pm"``, ``"min"``, ``"max"``) call SciPy's Parks-McClellan program,
compiled with the design module (``runtime/design/remez.h``, copied from
SciPy's ``scipy/signal/_sigtoolsmodule.cc``).

Design is a few FFTs and one small solve on a few hundred samples, in NumPy
on the host; the public function returns a tensor.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np

from ._runtime import design_library


def _dinf(d1: float, d2: float) -> float:
    a1, a2, a3 = 5.309e-3, 7.114e-2, -4.761e-1
    a4, a5, a6 = -2.66e-3, -5.941e-1, -4.278e-1
    l10d1 = np.log10(d1)
    l10d2 = np.log10(d2)
    return float(
        (a1 * l10d1 * l10d1 + a2 * l10d1 + a3) * l10d2
        + (a4 * l10d1 * l10d1 + a5 * l10d1 + a6)
    )


def stopband_edge(
    tbw: float, pulse_type: str = "st", d1: float = 0.01, d2: float = 0.01
) -> float:
    """Where an SLR profile reaches its stopband, as a multiple of its
    half-width: the transition band spans ``1 -/+ D(d1, d2) / tbw`` half-widths
    about the nominal edge (Pauly et al., IEEE TMI 1991)."""
    _, d1, d2 = _calc_ripples(pulse_type, d1, d2)
    return 1.0 + _dinf(d1, d2) / tbw


def _calc_ripples(pulse_type: str, d1: float, d2: float) -> tuple[float, float, float]:
    if pulse_type == "st":
        scale = 1.0
    elif pulse_type == "ex":
        scale = np.sqrt(0.5)
        d1, d2 = np.sqrt(d1 / 2.0), d2 / np.sqrt(2.0)
    elif pulse_type == "se":
        scale = 1.0
        d1, d2 = d1 / 4.0, np.sqrt(d2)
    elif pulse_type == "inv":
        scale = 1.0
        d1, d2 = d1 / 8.0, np.sqrt(d2 / 2.0)
    elif pulse_type == "sat":
        scale = np.sqrt(0.5)
        d1, d2 = d1 / 2.0, np.sqrt(d2)
    else:
        raise ValueError("a pulse is of kind 'st', 'ex', 'se', 'inv' or 'sat'")
    return float(scale), float(d1), float(d2)


def _firls_odd(numtaps: int, bands, desired, weight) -> np.ndarray:
    """SciPy's ``signal.firls`` for an odd number of taps and bands given as
    fractions of Nyquist: the linear-phase filter closest, in weighted least
    squares, to gains that are linear over each band."""
    half = (numtaps - 1) // 2
    bands = np.asarray(bands, dtype=float).reshape(-1, 2)
    desired = np.asarray(desired, dtype=float).reshape(-1, 2)
    weight = np.asarray(weight, dtype=float)
    if (bands < 0).any() or (np.diff(bands.ravel()) < 0).any():
        raise ValueError(
            "the transition these ripples need is wider than the band: raise "
            "the time-bandwidth product or loosen the ripples"
        )
    if (bands > 1).any():
        raise ValueError(
            "the pulse's band edges leave its sampled bandwidth: use more "
            "samples or a lower time-bandwidth product"
        )
    # Q(k, n) = q(k - n) + q(k + n): a Toeplitz plus a Hankel matrix, with
    # q(n) the weighted integral of cos(pi n f) over the bands.
    n = np.arange(numtaps)[:, None, None]
    q = np.dot(np.diff(np.sinc(bands * n) * bands, axis=2)[:, :, 0], weight)
    index = np.arange(half + 1)
    matrix = (
        q[np.abs(index[:, None] - index[None, :])] + q[index[:, None] + index[None, :]]
    )
    n = n[: half + 1]
    slope = np.diff(desired, axis=1) / np.diff(bands, axis=1)
    offset = desired[:, [0]] - bands[:, [0]] * slope
    b = bands * (slope * bands + offset) * np.sinc(bands * n)
    b[0] -= slope * bands * bands / 2.0
    b[1:] += slope * np.cos(n[1:] * np.pi * bands) / (np.pi * n[1:]) ** 2
    b = np.dot(np.diff(b, axis=2)[:, :, 0], weight)
    # SciPy solves the positive system and falls back to least squares where
    # it is singular to working precision.
    if np.linalg.cond(matrix, 1) < 1.0 / np.finfo(float).eps:
        a = np.linalg.solve(matrix, b)
    else:
        a = np.linalg.lstsq(matrix, b, rcond=np.finfo(float).eps)[0]
    return np.hstack((a[:0:-1], 2 * a[0], a[1:]))


def _firls(n: int, bands, desired, weight) -> np.ndarray:
    """An ``n``-sample least-squares filter, bands as fractions of Nyquist."""
    h = _firls_odd(n + 1, bands, desired, weight)
    # MATLAB's firls result is shifted by half a sample relative to SciPy.
    phase = np.exp(
        1j
        * 2.0
        * np.pi
        / (2.0 * (n + 1))
        * np.concatenate((np.arange(0, n / 2 + 1), np.arange(-n / 2, 0)))
    )
    return np.fft.ifft(np.fft.fft(h) * phase)[:n]


def _least_squares(n: int, tbw: float, d1: float, d2: float) -> np.ndarray:
    transition = _dinf(d1, d2) / tbw
    bands = np.asarray(
        [0.0, (1.0 - transition) * tbw / 2.0, (1.0 + transition) * tbw / 2.0, n / 2.0]
    ) / (n / 2.0)
    return np.real(_firls(n, bands, [1.0, 1.0, 0.0, 0.0], [1.0, d1 / d2]))


def _check_design(n: int, tbw: float, d1: float, d2: float) -> None:
    if n < 8 or n % 2:
        raise ValueError("an SLR pulse has an even number of samples, at least 8")
    if tbw <= 0:
        raise ValueError("the time-bandwidth product is positive")
    if not 0 < d1 < 1 or not 0 < d2 < 1:
        raise ValueError("the passband and stopband ripples lie in (0, 1)")


def _minimum_phase_spectrum(magnitude: np.ndarray) -> np.ndarray:
    log_magnitude = np.log(np.maximum(np.abs(magnitude), np.finfo(float).tiny))
    spectrum = np.fft.fft(log_magnitude)
    causal = np.zeros_like(spectrum)
    causal[0] = spectrum[0]
    causal[1 : magnitude.size // 2] = 2.0 * spectrum[1 : magnitude.size // 2]
    causal[magnitude.size // 2] = spectrum[magnitude.size // 2]
    return np.exp(np.fft.ifft(causal))


def _remez(
    numtaps: int, bands, desired, weight, maxiter: int = 25, grid_density: int = 16
):
    """``scipy.signal.remez(numtaps, bands, desired, weight=weight, fs=1.0)``:
    the equiripple filter by SciPy's own Parks-McClellan program, compiled
    with the design module."""
    lib = design_library()
    if lib is None:
        raise RuntimeError(
            "the gradient and pulse design module is not built for this machine; "
            "run tools/build_modules.py"
        )
    bands = np.ascontiguousarray(bands, dtype=np.float64)
    desired = np.ascontiguousarray(desired, dtype=np.float64)
    weight = np.ascontiguousarray(weight, dtype=np.float64)
    if bands.size != 2 * desired.size or weight.size != desired.size:
        raise ValueError(
            "The inputs desired and weight must have same length.\n  "
            "The input bands must have twice this length."
        )
    taps = np.zeros(int(numtaps), dtype=np.float64)
    error = lib.mrlang_cpu_design_remez(
        taps.ctypes.data,
        int(numtaps),
        bands.ctypes.data,
        desired.ctypes.data,
        weight.ctypes.data,
        desired.size,
        int(maxiter),
        int(grid_density),
    )
    if error is not None:
        raise ValueError(error.decode())
    return taps


def _transition_bands(n: int, tbw: float, transition: float) -> np.ndarray:
    return (
        np.asarray(
            [
                0.0,
                (1.0 - transition) * tbw / 2.0,
                (1.0 + transition) * tbw / 2.0,
                n / 2.0,
            ]
        )
        / n
    )


def _linear_phase(n: int, tbw: float, d1: float, d2: float) -> np.ndarray:
    transition = _dinf(d1, d2) / tbw
    bands = _transition_bands(n, tbw, transition)
    return _remez(n, bands, [1.0, 0.0], [1.0, d1 / d2])


def _factor_minimum_phase(h: np.ndarray) -> np.ndarray:
    length = h.size
    padded_length = int(128 * 2 ** np.ceil(np.log2(length)))
    pad_left = int(np.ceil((padded_length - length) / 2.0))
    pad_right = int(np.floor((padded_length - length) / 2.0))
    # Centred, so the linear-phase filter's spectrum is its real, zero-phase
    # amplitude: lifted above zero, that has a spectral square root.
    padded = np.pad(h, (pad_left, pad_right))
    spectrum = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(padded)))
    positive = spectrum - np.min(np.real(spectrum)) * 1.000001
    minimum_phase = _minimum_phase_spectrum(np.sqrt(np.abs(positive)))
    impulse = np.fft.ifft(np.fft.ifftshift(np.conj(minimum_phase)))
    return impulse[: (length + 1) // 2]


def _minimum_phase(n: int, tbw: float, d1: float, d2: float) -> np.ndarray:
    n2 = 2 * n - 1
    transition = 0.5 * _dinf(2.0 * d1, 0.5 * d2 * d2) / tbw
    bands = _transition_bands(n, tbw, transition)
    linear = _remez(n2, bands, [1.0, 0.0], [1.0, 2.0 * d1 / (0.5 * d2 * d2)])
    return _factor_minimum_phase(linear)


def _windowed_sinc(n: int, lobes: float) -> np.ndarray:
    x = np.arange(-n / 2, n / 2) / (n / 2)
    arg = lobes * 2.0 * np.pi * x + 1e-5
    result = np.sin(arg) / arg
    result *= 0.54 + 0.46 * np.cos(np.pi * x)
    return result * (4.0 * lobes / n)


def _beta_to_alpha(beta: np.ndarray) -> np.ndarray:
    n = beta.size
    padded = np.zeros(n * 16, dtype=np.complex128)
    padded[:n] = beta
    beta_spectrum = np.fft.fft(padded)
    peak = np.max(np.abs(beta_spectrum))
    if peak >= 1.0:
        beta_spectrum /= 1e-7 + peak
    alpha_spectrum = _minimum_phase_spectrum(np.sqrt(1.0 - np.abs(beta_spectrum) ** 2))
    alpha = np.fft.fft(alpha_spectrum) / padded.size
    return alpha[:n][::-1]


def _alpha_beta_to_rf(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    n = alpha.size
    rf = np.zeros(n, dtype=np.complex128)
    alpha = alpha.astype(np.complex128, copy=True)
    beta = beta.astype(np.complex128, copy=True)
    for index in range(n - 1, -1, -1):
        cosine = np.sqrt(1.0 / (1.0 + np.abs(beta[index] / alpha[index]) ** 2))
        sine = np.conj(cosine * beta[index] / alpha[index])
        rf[index] = 2.0 * np.arctan2(np.abs(sine), cosine) * np.exp(1j * np.angle(sine))
        if index > 0:
            alpha_tmp = cosine * alpha + sine * beta
            beta_tmp = -np.conj(sine) * alpha + cosine * beta
            alpha = alpha_tmp[1 : index + 1]
            beta = beta_tmp[:index]
    return rf


def _beta_to_rf(beta: np.ndarray, cancel_alpha_phase: bool) -> np.ndarray:
    alpha = _beta_to_alpha(beta)
    if cancel_alpha_phase:
        beta_spectrum = np.fft.fft(beta) * np.exp(
            -1j * np.angle(np.fft.fft(alpha[::-1]))
        )
        beta = np.fft.ifft(beta_spectrum)
    return _alpha_beta_to_rf(alpha, beta)


#: Flip, in rad, each large-tip kind of pulse is designed for.
NOMINAL_FLIP = {"ex": np.pi / 2.0, "sat": np.pi / 2.0, "se": np.pi, "inv": np.pi}

#: Most flippable roots the exhaustive search accepts (``2**20`` pulses).
MAX_ROOT_FLIP_CANDIDATES = 20

#: Longest core of a recursive train's design: longer ones are resampled
#: (pypulseqpp, ``RECURSIVE_SAMPLES``).
RECURSIVE_SAMPLES = 256

#: Longest root-flipped design: longer pulses are designed at this many
#: samples and resampled, since root finding costs the cube of the length.
ROOT_FLIP_SAMPLES = 256


def _leja(roots: np.ndarray) -> np.ndarray:
    """Order polynomial roots so the polynomial rebuilds from them accurately.

    Each root taken is the one farthest, as a product of distances, from those
    already taken (Lang and Frenzel, Rice University ECE TR93-08, 1993), which
    keeps the partial products of a sequential rebuild from over- or
    underflowing.
    """
    x = np.asarray(roots, dtype=np.complex128).ravel()
    n = x.size
    if n < 2:
        return x.copy()
    a = np.tile(x.reshape(1, n), (n + 1, 1))
    a[0, :] = np.abs(a[0, :])
    tmp = np.zeros(n + 1, dtype=np.complex128)
    index = int(np.argmax(np.abs(a[0, :])))
    if index != 0:
        tmp[:] = a[:, 0]
        a[:, 0] = a[:, index]
        a[:, index] = tmp
    taken = np.zeros(n, dtype=np.complex128)
    taken[0] = a[n - 1, 0]
    a[1, 1:] = np.abs(a[1, 1:] - taken[0])
    product = a[0, 0:n]
    for step in range(1, n - 1):
        product = np.multiply(product, a[step, :])
        index = int(np.argmax(np.abs(product[step:]))) + step
        if step != index:
            tmp[:] = a[:, step]
            a[:, step] = a[:, index]
            a[:, index] = tmp
            tmp[0] = product[step]
            product[step] = product[index]
            product[index] = tmp[0]
        taken[step] = a[n - 1, step]
        a[step + 1, (step + 1) : n] = np.abs(a[step + 1, (step + 1) :] - taken[step])
    return a[n, :]


#: The largest |beta| a root-flipped pulse is scaled to when its centre is
#: set: alpha is found from 1 - |beta|^2, which must stay above zero.
BETA_CEILING = 0.999


def _flipped_pulse(
    roots, flips, target: float, n: int, centre: float | None = None
) -> np.ndarray:
    """The pulse whose beta has ``roots``, ``flips`` reflected, spectral peak
    ``target``; or, with ``centre``, that value at the centre of the band,
    where the peak then stays a pulse can play (``BETA_CEILING``)."""
    roots = np.where(flips, 1.0 / np.conj(roots), roots)
    beta = np.zeros(n, dtype=np.complex128)
    beta[n - roots.size - 1 :] = np.poly(roots)
    padded = 1 << int(np.ceil(np.log2(16 * n)))
    spectrum = np.abs(np.fft.fft(beta, padded))
    scale = target / spectrum.max()
    if centre is not None:
        raised = centre / spectrum[0]
        if raised * spectrum.max() <= max(target, BETA_CEILING):
            scale = raised
    beta *= scale
    return _beta_to_rf(beta, False)


def _root_flip_search(roots, candidates, target: float, n: int):
    """The flips of lowest peak among every subset of the candidate roots."""
    lib = design_library()
    if lib is None:
        raise RuntimeError(
            "the gradient and pulse design module is not built for this machine; "
            "run tools/build_modules.py"
        )
    roots = np.ascontiguousarray(roots, dtype=np.complex128)
    flippable = np.ascontiguousarray(np.nonzero(candidates)[0], dtype=np.int64)
    pattern, peak = ctypes.c_uint64(), ctypes.c_double()
    error = lib.mrlang_cpu_design_root_flip(
        roots.ctypes.data,
        roots.size,
        flippable.ctypes.data,
        flippable.size,
        float(target),
        int(n),
        ctypes.byref(pattern),
        ctypes.byref(peak),
    )
    if error is not None:
        raise ValueError(error.decode())
    flips = np.zeros(roots.size, dtype=bool)
    for j, index in enumerate(flippable):
        flips[index] = bool((pattern.value >> j) & 1)
    return flips, peak.value


def _root_flip(
    beta: np.ndarray, d1: float, pulse_type: str, time_bandwidth_product: float
) -> np.ndarray:
    """The lowest-peak pulse among every flip of beta's passband roots.

    Reflecting a root ``r`` to ``1 / conj(r)`` scales ``|beta|`` on the unit
    circle -- the slice profile -- by a constant, which rescaling to the
    nominal flip removes, and changes only its phase: the flips set how the RF
    energy spreads in time, not the slice (Sharma, Lustig and Grissom, Magn
    Reson Med 75:227, 2016). Candidates are the roots off the unit circle (the
    stopband's zeros lie on it) at passband angles; every subset is tried.
    """
    n = beta.size
    target = float(np.sin(NOMINAL_FLIP[pulse_type] / 2.0 + np.arctan(2.0 * d1) / 2.0))
    roots = _leja(np.roots(beta))
    candidates = (np.abs(1.0 - np.abs(roots)) > 0.004) & (
        np.abs(np.angle(roots)) < time_bandwidth_product / n * np.pi
    )
    count = int(candidates.sum())
    if count > MAX_ROOT_FLIP_CANDIDATES:
        raise ValueError(
            f"root flipping would search 2**{count} pulses, above "
            f"2**{MAX_ROOT_FLIP_CANDIDATES}; lower the time-bandwidth product"
        )
    flips, _ = _root_flip_search(roots, candidates, target, n)
    # The nominal flip is the one at the centre of the slice (Matteo,
    # 2026-12-23), as for the pulses that are not root-flipped, whose beta has
    # a gain of 1 there.  pypulseqpp 0.0.111, after SigPy, sets the peak of
    # the profile to the top of the ripple instead, which leaves the centre
    # of a 90 degree pulse up to 7 % over the flip or 2 % under it.  A 180
    # degree pulse cannot be raised (|beta| is at most 1 and its profile
    # peaks beside the centre): there nothing changes, and the centre stays
    # under the flip by the ripple.
    centre = float(np.sin(NOMINAL_FLIP[pulse_type] / 2.0))
    return _flipped_pulse(roots, flips, target, n, centre)


def _resampled(rf: np.ndarray, n: int) -> np.ndarray:
    """``rf`` at ``n`` samples over the same duration.

    Each sample of an SLR pulse represents the rotation during one dwell, so the
    interpolated waveform is scaled by the ratio of the dwells.
    """
    coarse = (np.arange(rf.size) + 0.5) / rf.size
    fine = (np.arange(n) + 0.5) / n
    return (rf.size / n) * (
        np.interp(fine, coarse, rf.real) + 1j * np.interp(fine, coarse, rf.imag)
    )


def design_slr(
    n: int,
    time_bandwidth_product: float,
    *,
    pulse_type: str = "st",
    filter_type: str = "ls",
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = False,
    root_flip: bool = False,
) -> np.ndarray:
    """An ``n``-sample SLR waveform, before any flip-angle scaling: the beta
    filter for ``"st"``, otherwise radians per sample at
    ``NOMINAL_FLIP[pulse_type]``.  (pypulseqpp, ``design_slr``.)"""
    _check_design(n, time_bandwidth_product, passband_ripple, stopband_ripple)
    if root_flip and pulse_type not in NOMINAL_FLIP:
        raise ValueError(
            "root flipping needs a nominal flip: a pulse of kind 'ex', 'se', "
            "'inv' or 'sat'"
        )
    if root_flip and cancel_alpha_phase:
        raise ValueError(
            "root flipping picks the pulse by its peak, which cancelling the "
            "alpha phase would then change"
        )
    return _design(
        n,
        float(time_bandwidth_product),
        pulse_type,
        filter_type,
        float(passband_ripple),
        float(stopband_ripple),
        bool(cancel_alpha_phase),
        bool(root_flip),
    ).copy()


@lru_cache(maxsize=32)
def _design(
    n: int,
    time_bandwidth_product: float,
    pulse_type: str,
    filter_type: str,
    passband_ripple: float,
    stopband_ripple: float,
    cancel_alpha_phase: bool,
    root_flip: bool,
) -> np.ndarray:
    if root_flip and n > ROOT_FLIP_SAMPLES:
        coarse = _design(
            ROOT_FLIP_SAMPLES,
            time_bandwidth_product,
            pulse_type,
            filter_type,
            passband_ripple,
            stopband_ripple,
            cancel_alpha_phase,
            root_flip,
        )
        return _resampled(coarse, n)
    scale, d1, d2 = _calc_ripples(pulse_type, passband_ripple, stopband_ripple)
    if filter_type == "ls":
        beta = _least_squares(n, time_bandwidth_product, d1, d2)
    elif filter_type == "ms":
        beta = _windowed_sinc(n, time_bandwidth_product / 4.0)
    elif filter_type == "pm":
        beta = _linear_phase(n, time_bandwidth_product, d1, d2)
    elif filter_type == "min":
        beta = _minimum_phase(n, time_bandwidth_product, d1, d2)[::-1]
    elif filter_type == "max":
        beta = _minimum_phase(n, time_bandwidth_product, d1, d2)
    else:
        raise ValueError(
            "a filter is 'ls' (least squares), 'pm' (equiripple), 'min' or 'max' "
            "(equiripple, minimum or maximum phase) or 'ms' (windowed sinc)"
        )

    if pulse_type == "st":
        return np.asarray(beta, dtype=np.complex128)
    if root_flip:
        return _root_flip(
            scale * np.asarray(beta, dtype=np.complex128),
            d1,
            pulse_type,
            time_bandwidth_product,
        )
    return _beta_to_rf(scale * beta, cancel_alpha_phase)


# ---------------------------------------------------------------------------
# Slabs divided into sub-slices (gSlider, Hadamard) and trains of pulses with
# one transverse profile: copied from pypulseqpp's ``_slr.py``, which derives
# them from SigPy's ``dz_gslider_b``, ``dz_hadamard_b`` and
# ``dz_recursive_rf``.  Two SciPy routines are written out (``_analytic``,
# ``_hadamard``); the Blackman window is NumPy's.


def _analytic(x: np.ndarray) -> np.ndarray:
    """The analytic signal of real ``x`` (SciPy's ``hilbert``)."""
    n = x.size
    weight = np.zeros(n)
    if n % 2 == 0:
        weight[0] = weight[n // 2] = 1.0
        weight[1 : n // 2] = 2.0
    else:
        weight[0] = 1.0
        weight[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(np.fft.fft(x) * weight)


def _hadamard(order: int) -> np.ndarray:
    """Sylvester's Hadamard matrix of a power-of-two ``order`` (SciPy's
    ``hadamard``)."""
    matrix = np.array([[1]])
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def _to_baseband(h: np.ndarray, shift: int) -> np.ndarray:
    """Keep the positive-frequency band of real ``h`` and move it from ``shift`` to DC.

    ``shift`` is in cycles per ``h.size`` samples.
    """
    n = h.size
    carrier = np.exp(-1j * 2.0 * np.pi / n * shift * np.arange(n)) / 2.0
    return _analytic(np.real(h)) * carrier * np.exp(-1j * np.pi / n * shift)


def _large_tip(beta: np.ndarray, flip_angle: float, cancel_alpha_phase: bool):
    """Return the pulse tipping by ``flip_angle`` where ``|beta|`` is one."""
    return _beta_to_rf(np.sin(flip_angle / 2) * beta, cancel_alpha_phase)


def _check_slab(n: int, tbw: float, d1: float, d2: float, subbands: int) -> float:
    """Validate a sub-band design and return its fractional transition width.

    Raises ``ValueError`` if the slab, shifted to ``n // 4`` cycles per ``n``
    samples, would reach DC or Nyquist, or if a sub-band is no wider than a
    transition.
    """
    _check_design(n, tbw, d1, d2)
    transition = _dinf(d1, d2) / tbw
    if (1.0 + transition) * tbw / 2.0 >= n // 4:
        raise ValueError(
            f"a time-bandwidth product of {tbw} does not fit {n} samples; "
            "lengthen the pulse or lower it"
        )
    if tbw / subbands <= _dinf(d1, d2):
        raise ValueError(
            f"{subbands} sub-slices of a time-bandwidth product of {tbw} are "
            "narrower than their transitions; raise it above "
            f"{_dinf(d1, d2) * subbands:.1f}"
        )
    return transition


def _gslider_beta(n, tbw, g, subslice, d1, d2, ftw, phase):
    """Return the gSlider beta: ``subslice``, in the design's band order, at
    ``phase``."""
    tilt = np.exp(1j * phase)
    if g == 1:
        beta = _least_squares(n, tbw, d1, d2)
    elif g % 2 and subslice == g // 2:
        # The centred sub-slice is at DC already: a notch and the band it
        # leaves, designed together and summed with the band's phase.
        bands = np.asarray(
            [
                0,
                (1 / g - ftw) * tbw / 2,
                (1 / g + ftw) * tbw / 2,
                (1 - ftw) * tbw / 2,
                (1 + ftw) * tbw / 2,
                n / 2,
            ]
        ) / (n / 2)
        weight = [1.0, 1.0, d1 / d2]
        beta = _firls(n, bands, [0, 0, 1, 1, 0, 0], weight) + tilt * _firls(
            n, bands, [1, 1, 0, 0, 0, 0], weight
        )
    else:
        # Off-centre sub-slices are designed one-sided about ``shift`` and
        # brought down to DC, so the band can carry a complex weight.
        shift = n // 4
        centre = shift + (subslice + 0.5 - g / 2) * tbw / g
        half, edge = tbw / g / 2, ftw * tbw / 2
        left = [shift - (1 + ftw) * tbw / 2, shift - (1 - ftw) * tbw / 2]
        right = [shift + (1 - ftw) * tbw / 2, shift + (1 + ftw) * tbw / 2]
        if 0 < subslice < g - 1:
            inner = [
                centre - half - edge,
                centre - half + edge,
                centre + half - edge,
                centre + half + edge,
            ]
            notch, sub = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
            weight = [d1 / d2, 1, 1, 1, d1 / d2]
        elif subslice == 0:
            inner = [centre + half - edge, centre + half + edge]
            notch, sub = [0, 0, 0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 0, 0]
            weight = [d1 / d2, 1, 1, d1 / d2]
        else:
            inner = [centre - half - edge, centre - half + edge]
            notch, sub = [0, 0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0]
            weight = [d1 / d2, 1, 1, d1 / d2]
        bands = np.asarray([0, *left, *inner, *right, n / 2]) / (n / 2)
        beta = _to_baseband(
            _firls(n, bands, notch, weight), shift
        ) + tilt * _to_baseband(_firls(n, bands, sub, weight), shift)
    return beta


def _hadamard_beta(n, tbw, encode, d1, d2, ftw):
    """Return the slab beta whose sub-bands, in the design's band order,
    ``encode`` signs."""
    encode = np.asarray(encode)
    order = encode.size
    if np.all(encode == 1):
        return _least_squares(n, tbw, d1, d2)
    shift = n // 4
    half, edge = tbw / order / 2, ftw * tbw / 2
    # Neighbouring sub-bands of one sign merge into one band with no
    # transition between them.
    bands, desired, weight = [0.0, shift - (1 + ftw) * tbw / 2], [0, 0], [d1 / d2]
    for k in range(order):
        centre = shift + (k + 0.5 - order / 2) * tbw / order
        if k == 0 or encode[k] != encode[k - 1]:
            bands.append(centre - half + edge)
            desired.append(encode[k])
        if k == order - 1 or encode[k] != encode[k + 1]:
            bands.append(centre + half - edge)
            desired.append(encode[k])
            weight.append(1.0)
    bands += [shift + (1 + ftw) * tbw / 2, n / 2]
    desired += [0, 0]
    weight.append(d1 / d2)
    bands = np.asarray(bands) / (n / 2)
    desired = np.asarray(desired)
    positive = _firls(n, bands, (desired > 0).astype(float), weight)
    negative = _firls(n, bands, (desired < 0).astype(float), weight)
    beta = _to_baseband(positive - negative, shift)
    return beta


def design_gslider(
    n: int,
    time_bandwidth_product: float,
    num_subslices: int,
    subslice: int,
    *,
    flip_angle: float,
    phase: float = np.pi,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
) -> np.ndarray:
    """Return a gSlider pulse in radians per sample: ``subslice`` at ``phase``.

    Derived from SigPy's ``dz_gslider_b``. Sub-slices are counted from the
    lowest frequency; ``phase`` (rad) is relative to the rest of the slab.

    Parameters
    ----------
    n : int
        Samples in the pulse; even and at least 8.
    time_bandwidth_product : float
        Time-bandwidth product of the whole slab.
    num_subslices : int
        Sub-slices the slab is divided into.
    subslice : int
        Which one this pulse phases, counted from 0 at the lowest frequency.
    flip_angle : float
        Flip angle of the slab, in radians.
    phase : float, default=numpy.pi
        Phase of ``subslice`` relative to the rest of the slab, in radians.
    passband_ripple, stopband_ripple : float, default=0.01
        Ripple of the underlying filter design.
    cancel_alpha_phase : bool, default=True
        Remove the alpha phase from the waveform.

    Returns
    -------
    numpy.ndarray
        ``n`` complex samples, in radians per sample.

    Raises
    ------
    ValueError
        If ``subslice`` is outside ``[0, num_subslices)``, if ``n``, the
        ripples or the time-bandwidth product are out of range, or if the
        sub-slices are no wider than a transition.
    """
    g = int(num_subslices)
    if g < 1 or not 0 <= subslice < g:
        raise ValueError(f"subslice must lie in [0, {g}), got {subslice}")
    tbw, d1, d2 = float(time_bandwidth_product), passband_ripple, stopband_ripple
    ftw = _check_slab(n, tbw, d1, d2, g)
    # The design's bands run opposite to the frequency the pulse selects.
    beta = _gslider_beta(n, tbw, g, g - 1 - subslice, d1, d2, ftw, phase)
    return _large_tip(beta, flip_angle, cancel_alpha_phase)


def design_hadamard(
    n: int,
    time_bandwidth_product: float,
    order: int,
    row: int,
    *,
    flip_angle: float,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    cancel_alpha_phase: bool = True,
) -> np.ndarray:
    """Return a slab pulse in radians per sample, sub-bands signed by a Hadamard row.

    Derived from SigPy's ``dz_hadamard_b``. Row 0 is the plain slab; sub-bands
    are counted from the lowest frequency.

    Parameters
    ----------
    n : int
        Samples in the pulse; even and at least 8.
    time_bandwidth_product : float
        Time-bandwidth product of the whole slab.
    order : int
        Size of the Hadamard matrix, a power of two, which is also the
        sub-bands the slab is divided into.
    row : int
        Which row of it signs the sub-bands, counted from 0.
    flip_angle : float
        Flip angle of the slab, in radians.
    passband_ripple, stopband_ripple : float, default=0.01
        Ripple of the underlying filter design.
    cancel_alpha_phase : bool, default=True
        Remove the alpha phase from the waveform.

    Returns
    -------
    numpy.ndarray
        ``n`` complex samples, in radians per sample.

    Raises
    ------
    ValueError
        If ``order`` is not a power of two, if ``row`` is outside
        ``[0, order)``, if ``n``, the ripples or the time-bandwidth product
        are out of range, or if the sub-bands are no wider than a transition.
    """
    if order < 1 or order & (order - 1):
        raise ValueError(f"order must be a power of two, got {order}")
    if not 0 <= row < order:
        raise ValueError(f"row must lie in [0, {order}), got {row}")
    tbw, d1, d2 = float(time_bandwidth_product), passband_ripple, stopband_ripple
    ftw = _check_slab(n, tbw, d1, d2, order)
    # The design's bands run opposite to the frequency the pulse selects.
    beta = _hadamard_beta(n, tbw, _hadamard(order)[row][::-1], d1, d2, ftw)
    return _large_tip(beta, flip_angle, cancel_alpha_phase)


def _centred(transform, values):
    return np.fft.fftshift(transform(np.fft.ifftshift(values)))


def design_recursive_slr(
    n_segments: int,
    n: int,
    time_bandwidth_product: float,
    *,
    spin_echo: bool = False,
    refocusing_tbw: float = 8.0,
    zero_pad: int = 4,
    window: float = 1.75,
    cancel_alpha_phase: bool = True,
    relaxation: float = 0.0,
    use_mz: bool = True,
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
):
    """Return SLR pulses, in radians per sample, that each leave the same
    transverse profile.

    Only Mz is carried between segments, so transverse magnetisation is
    assumed spoiled. The flips grow to 90 degrees at the last segment; with
    ``use_mz`` every beta is solved against the longitudinal profile the
    earlier pulses left, so the slice profile holds across segments too.
    ``relaxation`` is the recovery between segments, ``1 - exp(-segment_tr /
    t1)``, and is ignored with ``spin_echo``. Derived from SigPy's
    ``dz_recursive_rf``.

    Parameters
    ----------
    n_segments : int
        Segments the train holds.
    n : int
        Samples in each pulse's core; even and at least 8.
    time_bandwidth_product : float
        Time-bandwidth product of the designed profile.
    spin_echo : bool, default=False
        Design the train around a refocusing pulse, which also takes
        ``relaxation`` out of the solution.
    refocusing_tbw : float, default=8.0
        Time-bandwidth product of that refocusing pulse.
    zero_pad : int, default=4
        Padding factor the profiles are solved over.
    window : float, default=1.75
        Pulse length in cores, the excess being the Blackman taper.
    cancel_alpha_phase : bool, default=True
        Remove the alpha phase from each waveform.
    relaxation : float, default=0.0
        Longitudinal recovery between segments, ``1 - exp(-segment_tr / t1)``.
    use_mz : bool, default=True
        Solve each beta against the longitudinal profile the earlier pulses
        left, rather than against the nominal one.
    passband_ripple, stopband_ripple : float, default=0.01
        Ripple of the underlying filter design.

    Returns
    -------
    pulses : numpy.ndarray
        One column per segment, in radians per sample: an ``n``-sample core plus
        ``round((window - 1) * n)`` samples of Blackman taper split either side.
    refocusing : numpy.ndarray or None
        The spin-echo refocusing pulse over the same samples, or None.
    """
    fft = lambda values: _centred(np.fft.fft, values)  # noqa: E731
    ifft = lambda values: _centred(np.fft.ifft, values)  # noqa: E731
    length = int(zero_pad * n)
    pad = (length - n) // 2
    d1, d2 = passband_ripple, stopband_ripple

    if spin_echo:
        scale, d1se, d2se = _calc_ripples("se", d1, d2)
        b_ref = np.zeros(length, dtype=np.complex128)
        b_ref[pad : pad + n] = scale * _least_squares(n, refocusing_tbw, d1se, d2se)
        rf_ref = _beta_to_rf(b_ref, False)
        bref = fft(b_ref)
        bref /= np.abs(bref).max()
        bref_mag = np.abs(bref)
        aref_mag = np.abs(np.sqrt(1 - bref_mag**2))
        flip_ref = 2 * np.arcsin(bref_mag[length // 2])

    flips = np.zeros(n_segments)
    flips[-1] = np.pi / 2
    for jj in range(n_segments - 2, -1, -1):
        shrink = np.cos(flip_ref) if spin_echo else 1.0
        flips[jj] = np.arctan(shrink * np.sin(flips[jj + 1]))

    core = round((window - 1) * n)
    taper = np.blackman(core)
    shape = np.concatenate((taper[: core // 2], np.ones(n), taper[core // 2 :]))
    left = (length - shape.size) // 2
    windowed = np.zeros(length)
    windowed[left : left + shape.size] = shape

    beta = np.zeros((length, n_segments), dtype=np.complex128)
    rf = np.zeros((length, n_segments), dtype=np.complex128)
    beta[pad : pad + n, 0] = _least_squares(n, time_bandwidth_product, d1, d2)
    spectrum = fft(beta[:, 0]) * np.exp(
        -1j * np.pi / length * np.arange(-length / 2, length / 2)
    )
    beta[:, 0] = ifft(spectrum / np.abs(spectrum).max()) * np.sin(flips[0] / 2)
    alpha = _beta_to_alpha(beta[:, 0])
    if cancel_alpha_phase:
        beta[:, 0] = np.fft.ifft(
            np.fft.fft(beta[:, 0]) * np.exp(-1j * np.angle(np.fft.fft(alpha[::-1])))
        )
    beta[:, 0] *= windowed
    rf[:, 0] = _beta_to_rf(beta[:, 0], False)
    B = fft(beta[:, 0])
    A = fft(_beta_to_alpha(beta[:, 0]))
    wanted = 2 * A * np.conj(B) * bref**2 if spin_echo else 2 * np.conj(A) * B

    mz = np.ones(length, dtype=np.complex128)
    for jj in range(1, n_segments):
        if spin_echo:
            mz = mz * (1 - 2 * (np.abs(A * bref_mag) ** 2 + np.abs(aref_mag * B) ** 2))
        else:
            mz = mz * (1 - 2 * np.abs(B) ** 2) * (1 - relaxation) + relaxation
        if use_mz:
            # |Mxy| = |Mz 2 a b| with |a| = sqrt(1 - |b|^2): a quadratic in |b|^2.
            gain = 4 * (bref_mag**4 if spin_echo else 1.0) * mz**2
            # 0 / 0 where the earlier pulses left nothing: no beta there.
            with np.errstate(invalid="ignore", divide="ignore"):
                root = np.real(np.sqrt(gain**2 - 4 * gain * np.abs(wanted) ** 2))
                magnitude = np.sqrt((-gain + root) / (-2 * gain))
            magnitude[np.isnan(magnitude)] = 0.0
            A = fft(_beta_to_alpha(ifft(magnitude)))
            B = wanted / (2 * np.conj(A) * mz)
        else:
            B = B * np.sin(flips[jj] / 2) / np.sin(flips[jj - 1] / 2)
        beta[:, jj] = ifft(B) * windowed
        B = fft(beta[:, jj])
        A = fft(_beta_to_alpha(beta[:, jj]))
        rf[:, jj] = _beta_to_rf(beta[:, jj], False)

    keep = slice(left, left + shape.size)
    return rf[keep], (rf_ref[keep] if spin_echo else None)


# B1-selective pulses: pypulseqpp's ``design_b1_selective``, after SigPy's
# ``sigpy.mri.rf.b1sel``.


def design_b1_selective(
    beta, dwell: float, centre_hz: float, *, split_and_reflect=True
):
    """Return the sign pattern and frequency sweep (Hz) of a B1-selective pulse.

    In the frame tilted onto the RF field, the constant-magnitude RF plays
    the part of a gradient -- its strength is the local B1 -- and the
    frequency sweep plays the part of the RF, so a filter ``beta``, in
    radians per ``dwell``, modulated to ``centre_hz`` and kept odd, selects
    that band of B1 (Grissom, Cao and Does, J Magn Reson 242:189, 2014;
    derived from SigPy's ``sigpy.mri.rf.b1sel``). Split and reflect keeps the
    selectivity at large tip. Both returned arrays hold ``2 * beta.size``
    samples: the RF is reversed over the first and last quarter, where the
    sweep is zero without ``split_and_reflect``.

    Parameters
    ----------
    beta : numpy.ndarray
        The filter to select with, in radians per ``dwell``.
    dwell : float
        Sample spacing, in s.
    centre_hz : float
        Where the selected band is centred, in Hz.
    split_and_reflect : bool, default=True
        Split the sweep and reflect it about the pulse, which keeps the
        selectivity at large tip.

    Returns
    -------
    signs : numpy.ndarray
        The sign of the constant-magnitude RF, per sample.
    sweep : numpy.ndarray
        The frequency sweep, in Hz, per sample.
    """
    n = beta.size
    half = n // 2
    t = np.arange(n) * dwell - n * dwell / 2
    carrier = np.exp(2j * np.pi * centre_hz * t)
    odd = np.imag(beta * carrier - beta[::-1] * np.conj(carrier))
    outer = (odd[half::-1], odd[n:half:-1])
    if not split_and_reflect:
        outer = tuple(0.0 * part for part in outer)
    sweep = np.concatenate((outer[0], odd, outer[1])) / (
        2.0 if split_and_reflect else 1.0
    )
    signs = np.concatenate((-np.ones(half), np.ones(n), -np.ones(half)))
    return signs, sweep / (2.0 * np.pi * dwell)
