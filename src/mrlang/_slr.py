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
(``_firls_odd``; BSD 3-Clause, ``third_party/SciPy``).  The equiripple
filters (``"pm"``, ``"min"``, ``"max"``), which need the Parks-McClellan
exchange, are not here yet.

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


def _flipped_pulse(roots, flips, target: float, n: int) -> np.ndarray:
    """The pulse whose beta has ``roots``, ``flips`` reflected, spectral peak
    ``target``."""
    roots = np.where(flips, 1.0 / np.conj(roots), roots)
    beta = np.zeros(n, dtype=np.complex128)
    beta[n - roots.size - 1 :] = np.poly(roots)
    padded = 1 << int(np.ceil(np.log2(16 * n)))
    beta *= target / np.abs(np.fft.fft(beta, padded)).max()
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
    return _flipped_pulse(roots, flips, target, n)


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
    elif filter_type in ("pm", "min", "max"):
        raise NotImplementedError(
            "equiripple filters ('pm', 'min', 'max') need the Parks-McClellan "
            "exchange, which is not in mrlang yet: use 'ls' or 'ms'"
        )
    else:
        raise ValueError("a filter is 'ls' (least squares) or 'ms' (windowed sinc)")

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
