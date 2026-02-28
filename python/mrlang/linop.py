"""Linear operators module."""

import numpy as np

from .core import LinOp


class FFT(LinOp):
    """
    Centered FFT linear operator.

    Applies an N-dimensional centered FFT along specified axes,
    with optional unitary scaling.

    Parameters
    ----------
    shape : tuple[int, ...]
        Shape of the input array.
    axes : tuple[int, ...] or None
        Axes along which to apply the FFT. Defaults to all axes.
    unitary : bool
        If True, apply unitary scaling (1/sqrt(N)).
    """

    def __init__(self, shape, axes=None, unitary=True):
        super().__init__(shape, shape)
        self.axes = axes
        self.unitary = unitary
        if axes is not None:
            self._scale = np.sqrt(np.prod([shape[a] for a in axes])) if unitary else 1.0
        else:
            self._scale = np.sqrt(np.prod(shape)) if unitary else 1.0

    def _forward(self, x):
        y = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(x, axes=self.axes), axes=self.axes), axes=self.axes)
        if self.unitary:
            y /= self._scale
        return y

    def _adjoint(self, x):
        y = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(x, axes=self.axes), axes=self.axes), axes=self.axes)
        if self.unitary:
            y *= self._scale
        return y


class iFFT(LinOp):
    """
    Centered inverse FFT linear operator.

    Parameters
    ----------
    shape : tuple[int, ...]
        Shape of the input array.
    axes : tuple[int, ...] or None
        Axes along which to apply the iFFT. Defaults to all axes.
    unitary : bool
        If True, apply unitary scaling.
    """

    def __init__(self, shape, axes=None, unitary=True):
        super().__init__(shape, shape)
        self.axes = axes
        self.unitary = unitary
        if axes is not None:
            self._scale = np.sqrt(np.prod([shape[a] for a in axes])) if unitary else 1.0
        else:
            self._scale = np.sqrt(np.prod(shape)) if unitary else 1.0

    def _forward(self, x):
        y = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(x, axes=self.axes), axes=self.axes), axes=self.axes)
        if self.unitary:
            y *= self._scale
        return y

    def _adjoint(self, x):
        y = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(x, axes=self.axes), axes=self.axes), axes=self.axes)
        if self.unitary:
            y /= self._scale
        return y


class Wavelet(LinOp):
    """
    Wavelet linear operator using a Haar wavelet decomposition.

    Parameters
    ----------
    shape : tuple[int, ...]
        Shape of the input array.
    axes : tuple[int, ...] or None
        Axes along which to apply the wavelet transform.
    level : int
        Decomposition level.
    """

    def __init__(self, shape, axes=None, level=1):
        super().__init__(shape, shape)
        self.axes = axes if axes is not None else tuple(range(len(shape)))
        self.level = level

    def _forward(self, x):
        result = x.copy().astype(np.complex64)
        for _ in range(self.level):
            for ax in self.axes:
                n = result.shape[ax]
                half = n // 2
                slc_even = [slice(None)] * result.ndim
                slc_odd = [slice(None)] * result.ndim
                slc_lo = [slice(None)] * result.ndim
                slc_hi = [slice(None)] * result.ndim
                slc_even[ax] = slice(0, n, 2)
                slc_odd[ax] = slice(1, n, 2)
                slc_lo[ax] = slice(0, half)
                slc_hi[ax] = slice(half, n)

                lo = (result[tuple(slc_even)] + result[tuple(slc_odd)]) / np.sqrt(2)
                hi = (result[tuple(slc_even)] - result[tuple(slc_odd)]) / np.sqrt(2)

                tmp = np.empty_like(result)
                tmp[tuple(slc_lo)] = lo
                tmp[tuple(slc_hi)] = hi
                result = tmp
        return result

    def _adjoint(self, x):
        result = x.copy().astype(np.complex64)
        for _ in range(self.level):
            for ax in reversed(self.axes):
                n = result.shape[ax]
                half = n // 2
                slc_even = [slice(None)] * result.ndim
                slc_odd = [slice(None)] * result.ndim
                slc_lo = [slice(None)] * result.ndim
                slc_hi = [slice(None)] * result.ndim
                slc_even[ax] = slice(0, n, 2)
                slc_odd[ax] = slice(1, n, 2)
                slc_lo[ax] = slice(0, half)
                slc_hi[ax] = slice(half, n)

                lo = result[tuple(slc_lo)]
                hi = result[tuple(slc_hi)]

                tmp = np.empty_like(result)
                tmp[tuple(slc_even)] = (lo + hi) / np.sqrt(2)
                tmp[tuple(slc_odd)] = (lo - hi) / np.sqrt(2)
                result = tmp
        return result


class Sense(LinOp):
    """
    SENSE encoding operator: applies coil sensitivities followed by FFT.

    Forward: y_c = FFT(S_c * x)
    Adjoint: x = sum_c S_c^H * iFFT(y_c)

    Parameters
    ----------
    sens_maps : np.ndarray
        Coil sensitivity maps with shape ``(ncoils, *spatial_shape)``.
    axes : tuple[int, ...] or None
        Spatial axes for the FFT (relative to each coil image).
    """

    def __init__(self, sens_maps, axes=None):
        self._sens = sens_maps
        ncoils = sens_maps.shape[0]
        spatial_shape = sens_maps.shape[1:]
        self._fft = FFT(spatial_shape, axes=axes)
        super().__init__(spatial_shape, (ncoils, *spatial_shape))

    def _forward(self, x):
        ncoils = self._sens.shape[0]
        return np.stack([self._fft.forward(self._sens[c] * x) for c in range(ncoils)])

    def _adjoint(self, y):
        ncoils = self._sens.shape[0]
        out = np.zeros(self.ishape, dtype=y.dtype)
        for c in range(ncoils):
            out += np.conj(self._sens[c]) * self._fft.adjoint(y[c])
        return out
