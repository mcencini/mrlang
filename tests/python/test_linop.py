"""mrlang linop tests."""

import numpy as np

import mrlang

def test_fft_forward_adjoint():
    x = np.ones((4, 4), dtype=np.complex64)
    fft = mrlang.FFTLinOp([4, 4])
    y = fft.forward(x)
    z = fft.adjoint(y)
    assert np.allclose(x, z)
