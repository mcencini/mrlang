"""Linear operators and their algebra.

Compose with ``@``, add with ``+``, scale with ``*`` and take adjoints with
``.H``.  ``A.N`` is the normal operator ``A.H @ A``.
"""

from ._base import Adjoint, Compose, Linop, Normal, Scale, ShapeError, Sum
from ._basic import (
    Custom,
    Diagonal,
    FiniteDifference,
    Identity,
    Permute,
    Reshape,
    Sampling,
    Stack,
)
from ._fourier import FFT
from ._mri import CartesianSense, Coils, NoncartesianSense, TimeSegmented
from ._nufft import NUFFT
from ._wavelet import Wavelet

__all__ = [
    "Linop",
    "ShapeError",
    "Compose",
    "Sum",
    "Scale",
    "Adjoint",
    "Normal",
    "Identity",
    "Diagonal",
    "Sampling",
    "FiniteDifference",
    "Reshape",
    "Permute",
    "Stack",
    "Custom",
    "FFT",
    "NUFFT",
    "Wavelet",
    "Coils",
    "CartesianSense",
    "NoncartesianSense",
    "TimeSegmented",
]
