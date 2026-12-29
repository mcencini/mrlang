"""The packaged native budget adapter reports invalid configuration to Python."""

import pytest
from mrlang._call import extension


def test_native_budget_guard():
    native = extension()
    if native is None:
        pytest.skip("needs the native call extension")

    largest = (1 << 63) - 1
    assert native.allowed(largest, 0, 0.0, -1) == largest
    assert native.allowed(largest, largest, 0.0, 100) == 100
    assert native.allowed(1000, 7000, 0.2, -2) == 500
    assert native.allowed(1000, 7000, 0.2, 100) == 100
    for share in (-0.01, 1.01, float("nan"), float("inf"), -float("inf")):
        with pytest.raises(RuntimeError, match="headroom"):
            native.allowed(1000, 0, share, -1)
    for free, own in ((-1, 0), (1000, -1)):
        with pytest.raises(RuntimeError, match="negative byte count"):
            native.allowed(free, own, 0.2, -1)
