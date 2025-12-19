"""mrlang linop tests."""

import numpy as np
import mrlang


def test_fft_forward_adjoint():
    x = np.ones((4, 4), dtype=np.complex64)

    # pass dimensions to the FFT operator
    fft = mrlang.FFT(N=4, M=4)

    y = fft.forward(x)
    z = fft.adjoint(y)

    # forward + adjoint should recover the original input (up to numerical precision)
    assert np.allclose(x, z)
