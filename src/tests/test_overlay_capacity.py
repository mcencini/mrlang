"""Capacity and ownership at the native-list / PyTorch storage boundary."""

import pytest
import torch
from mrlang._tape import _Cells


@pytest.mark.parametrize("count", (1, 2))
@pytest.mark.parametrize("width", (0, 1, 7))
@pytest.mark.parametrize("need", (0, 2, 8, 24))
def test_shared_block(count, width, need):
    # Two distinct operations use the same scratch at different times.
    shapes = [(2, width)] * count + [(1,), (need,), (need // 2,)]
    cells = _Cells(
        shapes, torch.complex64, "cpu", [(count + 1, 0, count), (count + 2, 0, count)]
    )
    given = torch.ones(1, dtype=torch.complex64)
    views = cells.filled({count: given})
    assert views[count].data_ptr() == given.data_ptr()
    storage = views[0].untyped_storage()
    assert storage.nbytes() == 8 * max(2 * width * count, need)
    for k, view in enumerate(views):
        assert tuple(view.shape) == shapes[k]
        if k == count:
            continue
        assert view.untyped_storage()._cdata == storage._cdata
        offset = 2 * width * k if k < count else 0
        assert view.storage_offset() == offset
        assert (offset + view.numel()) * view.element_size() <= storage.nbytes()
    for k in range(count):
        views[k].fill_(k + 1)
    for k in range(count):
        assert (views[k] == k + 1).all()


@pytest.mark.parametrize(
    "over",
    [
        [(-1, 0, 1)],
        [(2, -1, 1)],
        [(4, 0, 1)],
        [(0, 3, 2)],
        [(2, 0, 0)],
        [(3, 0, 3)],
        [(2, 1, 2)],
        [(3, 0, 2), (3, 2, 1)],
        [(3, 0, 2), (2, 1, 1)],
        [(2, 0, 1), (3, 2, 1)],
        [(2, 0, 2), (3, 0, 1)],
    ],
)
def test_malformed_overlay(over):
    with pytest.raises(ValueError, match="overlay"):
        _Cells([(4,)] * 4, torch.float32, "cpu", over).filled({})


def test_mismatched_lenders_and_bound_input():
    with pytest.raises(ValueError, match="overlay"):
        _Cells([(2,), (1, 2), (3,)], torch.float32, "cpu", [(2, 0, 2)]).filled({})
    cells = _Cells([(2,), (2,), (3,)], torch.float32, "cpu", [(2, 0, 2)])
    for k in range(3):
        with pytest.raises(ValueError, match="overlay"):
            cells.filled({k: torch.zeros(3 if k == 2 else 2)})
