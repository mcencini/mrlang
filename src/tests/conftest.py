"""Shared fixtures."""

import os

import pytest

# Choices by the formula alone, so that a test takes the same way each time and
# leaves nothing behind, in the processes it starts as well.  Tests of wisdom
# name a file of their own; MRLANG_TEST_WISDOM names one for a whole run, to
# test the ways found by trials on this machine as well.
os.environ["MRLANG_WISDOM"] = os.environ.get("MRLANG_TEST_WISDOM", "0")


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


@pytest.fixture
def card_kernels():
    """For tests of what is planned for a card, which no card is needed for but the
    libraries are: `tests` on GitHub builds those for the processor alone, `wheels`
    all of them."""
    from mrlang import _runtime

    needed = ("runtime_cuda.so", "callbacks_cuda.so")
    if not all(_runtime.kernel_path(name).is_file() for name in needed):
        pytest.skip("needs the libraries for cards")


@pytest.fixture(params=["cpu", "cuda"])
def derivative_device(request):
    """Run the same derivative contracts on every available backend."""
    import torch

    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    return request.param
