"""Noise whitening (pre-whitening) for multi-coil MRI.

Reference: Pruessmann et al., "SENSE: Sensitivity Encoding for Fast MRI",
MRM 1999 (Section on noise decorrelation).
"""

import numpy as np


def whitening(kspace, noise):
    """
    Pre-whiten multi-coil k-space data using a noise covariance estimate.

    Parameters
    ----------
    kspace : np.ndarray
        Multi-coil k-space with shape ``(ncoils, *spatial_dims)``.
    noise : np.ndarray
        Noise-only samples with shape ``(ncoils, nsamples)``.

    Returns
    -------
    np.ndarray
        Whitened k-space with shape ``(ncoils, *spatial_dims)``.
    """
    ncoils = kspace.shape[0]
    spatial_shape = kspace.shape[1:]

    # Estimate noise covariance
    Rn = (noise @ noise.conj().T) / noise.shape[1]

    # Cholesky decomposition: Rn = L L^H
    L = np.linalg.cholesky(Rn + 1e-6 * np.eye(ncoils, dtype=Rn.dtype))

    # Whitening matrix: W = L^{-1}
    W = np.linalg.inv(L)

    # Apply whitening
    kdata_flat = kspace.reshape(ncoils, -1)
    whitened = W @ kdata_flat

    return whitened.reshape(ncoils, *spatial_shape)
