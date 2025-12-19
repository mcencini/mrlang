"""Linear operators module."""

import numpy as np

from .. import _mrlang

class FFT:
    """FFT linear operator wrapping the C++ FftLinOp"""
    def __init__(self):
        self._op = _mrlang.FftLinOp()

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward FFT"""
        return self._op.forward(x)

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        """Adjoint FFT"""
        return self._op.adjoint(x)
