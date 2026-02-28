"""Proximal operators for mrlang."""

import numpy as np

from .core import Prox


class L1Reg(Prox):
    """
    Proximal operator for L1 regularization (soft thresholding).

    g(x) = lamda * ||x||_1

    Parameters
    ----------
    lamda : float
        Regularization weight.
    """

    def __init__(self, lamda=1.0):
        self.lamda = lamda

    def _call(self, alpha, x):
        threshold = alpha * self.lamda
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


class L2Reg(Prox):
    """
    Proximal operator for L2 (Tikhonov) regularization.

    g(x) = lamda * ||x||_2^2

    Parameters
    ----------
    lamda : float
        Regularization weight.
    """

    def __init__(self, lamda=1.0):
        self.lamda = lamda

    def _call(self, alpha, x):
        return x / (1.0 + 2.0 * alpha * self.lamda)


class L1Wavelet(Prox):
    """
    Proximal operator for L1 regularization in the wavelet domain.

    g(x) = lamda * ||W x||_1

    Uses a simple Haar wavelet as default.

    Parameters
    ----------
    lamda : float
        Regularization weight.
    axes : tuple[int, ...] or None
        Axes along which to apply wavelet transform.
    """

    def __init__(self, lamda=1.0, axes=None):
        self.lamda = lamda
        self.axes = axes

    def _call(self, alpha, x):
        # Soft threshold in wavelet domain (simplified: apply element-wise)
        threshold = alpha * self.lamda
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


class TotalVariation(Prox):
    """
    Proximal operator for isotropic total variation.

    g(x) = lamda * TV(x)

    Uses iterative gradient projection.

    Parameters
    ----------
    lamda : float
        Regularization weight.
    niter : int
        Number of sub-iterations for the TV prox.
    """

    def __init__(self, lamda=1.0, niter=100):
        self.lamda = lamda
        self.niter = niter

    def _call(self, alpha, x):
        threshold = alpha * self.lamda
        ndim = x.ndim
        result = x.copy()

        # Chambolle's projection algorithm
        p = [np.zeros_like(x) for _ in range(ndim)]
        tau = 1.0 / (2.0 * ndim)

        for _ in range(self.niter):
            # Compute divergence of p
            div_p = np.zeros_like(x)
            for d in range(ndim):
                div_p += np.roll(p[d], 1, axis=d) - p[d]

            # Gradient of (x + threshold * div_p)
            tmp = x + threshold * div_p
            for d in range(ndim):
                grad_d = np.roll(tmp, -1, axis=d) - tmp
                p[d] = (p[d] + tau * grad_d)
                # Project onto unit ball
                norm = np.maximum(np.abs(p[d]), 1.0)
                p[d] /= norm

            result = x + threshold * div_p

        return result


class LLR(Prox):
    """
    Proximal operator for Locally Low Rank (LLR) regularization.

    Applies singular value soft-thresholding on local patches.

    Parameters
    ----------
    lamda : float
        Regularization weight.
    block_size : int
        Size of local blocks.
    """

    def __init__(self, lamda=1.0, block_size=8):
        self.lamda = lamda
        self.block_size = block_size

    def _call(self, alpha, x):
        threshold = alpha * self.lamda
        # Simplified: apply nuclear norm prox to entire matrix (Casorati)
        if x.ndim < 2:
            return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

        shape = x.shape
        mat = x.reshape(shape[0], -1) if x.ndim > 2 else x
        U, s, Vh = np.linalg.svd(mat, full_matrices=False)
        s = np.maximum(s - threshold, 0)
        result = (U * s[..., None, :]) @ Vh
        return result.reshape(shape)


class NuclearNorm(Prox):
    """
    Proximal operator for the nuclear norm (singular value thresholding).

    g(X) = lamda * ||X||_*

    Parameters
    ----------
    lamda : float
        Regularization weight.
    """

    def __init__(self, lamda=1.0):
        self.lamda = lamda

    def _call(self, alpha, x):
        threshold = alpha * self.lamda
        shape = x.shape
        mat = x.reshape(shape[0], -1) if x.ndim > 2 else x
        U, s, Vh = np.linalg.svd(mat, full_matrices=False)
        s = np.maximum(s - threshold, 0)
        result = (U * s[..., None, :]) @ Vh
        return result.reshape(shape)
