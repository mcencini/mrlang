"""Nonlinear Inversion (NLINV) for parallel MRI.

Reference: Uecker et al., "ESPIRiT - An eigenvalue approach to
autocalibrating parallel MRI: Where SENSE meets GRAPPA", MRM 2014.
"""

import numpy as np


def nlinv(kspace, niter=10, alpha0=1.0, q=2.0 / 3.0):
    """
    Joint estimation of image and coil sensitivities via nonlinear inversion.

    Solves:  min_{x, c}  ||F S(c) x - y||^2 + alpha * R(x, c)

    using an iteratively regularized Gauss-Newton method.

    Parameters
    ----------
    kspace : np.ndarray
        Multi-coil k-space data with shape ``(ncoils, *spatial_dims)``.
    niter : int
        Number of Gauss-Newton iterations.
    alpha0 : float
        Initial regularization parameter.
    q : float
        Decay factor for regularization.

    Returns
    -------
    image : np.ndarray
        Reconstructed image with shape ``(*spatial_dims,)``.
    sens : np.ndarray
        Estimated coil sensitivities with shape ``(ncoils, *spatial_dims)``.
    """
    ncoils = kspace.shape[0]
    spatial_shape = kspace.shape[1:]

    # Initialize
    image = np.zeros(spatial_shape, dtype=np.complex64)
    sens = np.ones((ncoils, *spatial_shape), dtype=np.complex64) / np.sqrt(ncoils)

    alpha = alpha0
    for _ in range(niter):
        # Forward model: F(S * x) per coil
        predicted = np.stack([np.fft.fftn(sens[c] * image) for c in range(ncoils)])
        residual = kspace - predicted

        # Gradient step (simplified linearized update)
        grad_image = np.zeros_like(image)
        grad_sens = np.zeros_like(sens)
        for c in range(ncoils):
            backproj = np.fft.ifftn(residual[c])
            grad_image += np.conj(sens[c]) * backproj
            grad_sens[c] = np.conj(image) * backproj

        # Regularized update
        image = image + grad_image / (1.0 + alpha)
        sens = sens + grad_sens / (1.0 + alpha)

        # Normalize sensitivities
        rss = np.sqrt(np.sum(np.abs(sens) ** 2, axis=0))
        rss = np.maximum(rss, 1e-6)
        sens = sens / rss

        alpha *= q

    return image, sens
