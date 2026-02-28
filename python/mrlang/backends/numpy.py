"""NumPy backend for mrlang linear operators."""

import numpy as np


def fft(x, axes=None):
    """Centered FFT along given axes."""
    return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(x, axes=axes), axes=axes), axes=axes)


def ifft(x, axes=None):
    """Centered inverse FFT along given axes."""
    return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(x, axes=axes), axes=axes), axes=axes)
