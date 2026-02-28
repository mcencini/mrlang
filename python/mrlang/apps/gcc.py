"""Geometric Coil Compression (GCC).

Reference: Zhang et al., "Coil compression for accelerated imaging
with Cartesian sampling", MRM 2013.
"""

import numpy as np


def gcc(kspace, ncomp, axis=0):
    """
    Geometric coil compression along a readout axis.

    Parameters
    ----------
    kspace : np.ndarray
        Input k-space data with shape ``(ncoils, *spatial_dims)``.
    ncomp : int
        Number of virtual coils to keep.
    axis : int
        Readout axis along which to compute compression matrices
        (0-indexed among spatial dimensions, i.e., excluding the coil axis).

    Returns
    -------
    np.ndarray
        Compressed k-space with shape ``(ncomp, *spatial_dims)``.
    """
    ncoils = kspace.shape[0]
    spatial_shape = kspace.shape[1:]

    # Move readout axis to position 1 (first spatial axis after coils)
    perm = list(range(kspace.ndim))
    src = axis + 1
    perm.pop(src)
    perm.insert(1, src)
    kdata = np.transpose(kspace, perm)

    nreadout = kdata.shape[1]
    other_shape = kdata.shape[2:]
    other_size = int(np.prod(other_shape)) if len(other_shape) > 0 else 1

    # Reshape to (ncoils, nreadout, other)
    kdata = kdata.reshape(ncoils, nreadout, other_size)

    # Per-readout-line SVD compression with alignment
    compressed = np.zeros((ncomp, nreadout, other_size), dtype=kdata.dtype)
    prev_V = None

    for r in range(nreadout):
        mat = kdata[:, r, :]  # (ncoils, other_size)
        U, _, Vh = np.linalg.svd(mat, full_matrices=False)
        V = U[:, :ncomp]  # (ncoils, ncomp) compression matrix

        # Align with previous readout line
        if prev_V is not None:
            alignment = prev_V.conj().T @ V
            Ua, _, Vha = np.linalg.svd(alignment, full_matrices=False)
            V = V @ (Vha.conj().T @ Ua.conj().T)

        compressed[:, r, :] = V.conj().T @ mat
        prev_V = V

    # Reshape back
    out_shape = (ncomp, nreadout, *other_shape)
    compressed = compressed.reshape(out_shape)

    # Undo the axis permutation
    inv_perm = [0] * len(perm)
    for i, p in enumerate(perm):
        inv_perm[p] = i
    # Adjust: perm was for the original array; we need to invert it
    # Since we changed dim 0 to ncomp, just undo the spatial reorder
    inv_perm2 = list(range(compressed.ndim))
    inv_perm2.pop(1)
    inv_perm2.insert(src, 1)
    compressed = np.transpose(compressed, inv_perm2)

    return compressed
