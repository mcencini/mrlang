"""Shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _tight_function():
    """The Toeplitz function at 1e-6 in the tests, which compare ways of
    applying one operator to far below the transform's own tolerance.  The
    default (the operator's tolerance, as bartorch) has its own test."""
    from mrlang import _nufft

    before = _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING
    _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = 1e-6, 2.0
    yield
    _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = before
