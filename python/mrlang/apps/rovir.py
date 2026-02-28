"""ROVir (Region-Optimized Virtual coils) for signal suppression.

Reference: Bilgic et al., "ROVir: Region optimized virtual coils for
signal region separation in MRI", ISMRM 2017.
"""

import numpy as np


def rovir(calib, signal_mask, noise_mask, ncomp=None):
    """
    Compute ROVir virtual coil weights for signal region separation.

    Parameters
    ----------
    calib : np.ndarray
        Calibration images with shape ``(ncoils, *spatial_dims)``.
    signal_mask : np.ndarray
        Binary mask for the signal region of interest, shape ``(*spatial_dims,)``.
    noise_mask : np.ndarray
        Binary mask for the interference/noise region, shape ``(*spatial_dims,)``.
    ncomp : int or None
        Number of virtual coils. Defaults to ``ncoils``.

    Returns
    -------
    weights : np.ndarray
        Virtual coil combination weights with shape ``(ncomp, ncoils)``.
    """
    ncoils = calib.shape[0]
    if ncomp is None:
        ncomp = ncoils

    spatial_shape = calib.shape[1:]

    # Flatten spatial dims
    calib_flat = calib.reshape(ncoils, -1)  # (ncoils, nvoxels)
    signal_flat = signal_mask.ravel().astype(bool)
    noise_flat = noise_mask.ravel().astype(bool)

    # Signal covariance
    sig_data = calib_flat[:, signal_flat]  # (ncoils, nsig)
    Rs = (sig_data @ sig_data.conj().T) / max(sig_data.shape[1], 1)

    # Noise covariance
    noi_data = calib_flat[:, noise_flat]  # (ncoils, nnoise)
    Rn = (noi_data @ noi_data.conj().T) / max(noi_data.shape[1], 1)

    # Regularize
    Rn += 1e-6 * np.eye(ncoils, dtype=Rn.dtype)

    # Generalized eigenvalue problem: Rs w = lambda Rn w
    Rn_inv = np.linalg.inv(Rn)
    M = Rn_inv @ Rs
    eigenvalues, eigenvectors = np.linalg.eigh(M)

    # Sort by descending eigenvalue (highest SNR first)
    idx = np.argsort(eigenvalues)[::-1]
    weights = eigenvectors[:, idx[:ncomp]].T  # (ncomp, ncoils)

    return weights
