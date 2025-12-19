"""Linear operators module."""

import numpy as np

from .. import _mrlang


class FFT:
    """
    FFT linear operator wrapping C++ FFTLinOp.

    Parameters
    ----------
    shape : tuple[int]
        Dimensions of the input array
    flags : int
        Forward FFT flags
    center_flags : int
        fftshift / centered flags
    unitary_flags : int
        scaling for unitarity
    pre_flag : int
    pre_diag : np.ndarray or None
    post_flag : int
    post_diag : np.ndarray or None

    """

    def __init__(
        self,
        shape: tuple[int],
        flags: int = 0,
        center_flags: int = 0,
        unitary_flags: int = 0,
        pre_flag=0,
        pre_diag=None,
        post_flag=0,
        post_diag=None,
    ):
        pre_ptr = (
            pre_diag.ctypes.data_as(np.ctypeslib.c_void_p)
            if pre_diag is not None
            else None
        )
        post_ptr = (
            post_diag.ctypes.data_as(np.ctypeslib.c_void_p)
            if post_diag is not None
            else None
        )

        self._op = _mrlang.FFTLinOp(
            shape,
            flags,
            center_flags,
            unitary_flags,
            pre_flag,
            pre_ptr,
            post_flag,
            post_ptr,
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self._op.forward(x)

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        return self._op.adjoint(x)


class iFFT:
    """
    Inverse FFT linear operator wrapping C++ iFFTLinOp.

    Parameters
    ----------
    shape : tuple[int]
        Dimensions of the input array
    flags : int
        Forward FFT flags
    center_flags : int
        fftshift / centered flags
    unitary_flags : int
        scaling for unitarity
    pre_flag : int
    pre_diag : np.ndarray or None
    post_flag : int
    post_diag : np.ndarray or None

    """

    def __init__(
        self,
        shape,
        flags=0,
        center_flags=0,
        unitary_flags=0,
        pre_flag=0,
        pre_diag=None,
        post_flag=0,
        post_diag=None,
    ):
        pre_ptr = (
            pre_diag.ctypes.data_as(np.ctypeslib.c_void_p)
            if pre_diag is not None
            else None
        )
        post_ptr = (
            post_diag.ctypes.data_as(np.ctypeslib.c_void_p)
            if post_diag is not None
            else None
        )

        self._op = _mrlang.iFFTLinOp(
            shape,
            flags,
            center_flags,
            unitary_flags,
            pre_flag,
            pre_ptr,
            post_flag,
            post_ptr,
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self._op.forward(x)

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        return self._op.adjoint(x)
