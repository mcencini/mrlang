"""An invalid descriptor is refused by the actual CPython solver-list binding."""

import pytest
from mrlang import _call


def test_step_sizes():
    extension = _call.extension()
    if extension is None:
        pytest.skip("needs the native call extension")
    step = extension.Step()
    limit = (1 << 63) - 1
    assert step.array((limit,)) == 0  # just a descriptor, not a tensor allocation
    for shape in ((limit, 2), (limit // 2 + 1, 2)):
        with pytest.raises(RuntimeError, match="entry count does not fit int64_t"):
            step.array(shape)
    for shape in ((-1,), (0, -1), (-1, 0), (limit, 2, -1)):
        with pytest.raises(RuntimeError, match="negative extent"):
            step.array(shape)
    with pytest.raises(OverflowError):
        step.array((limit + 1,))
    assert step.array((limit, 2, 0)) == 1  # no overflow in a zero-sized product
    assert step.array(()) == 2  # scalar
    assert step.array((2, 3)) == 3  # rejected descriptors did not change the list
