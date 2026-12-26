"""Copies that turn the fastest axis (runtime/cuda/lines/turned.cuh), on the CPU."""

import ctypes

import card_on_host
import pytest
import torch
from mrlang import _layout

pytestmark = pytest.mark.skipif(
    card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir(),
    reason="no g++, or no C++ sources",
)


def table(values):
    return (ctypes.c_int64 * 4)(*values)


@pytest.fixture(scope="module")
def turned(tmp_path_factory):
    lib = card_on_host.library("solvers", tmp_path_factory.mktemp("turned"))
    fn = lib.mrlang_cuda_turned
    fn.argtypes = [
        *(ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)) * 2,
        *(ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_void_p),
    ]

    def run(x, y):
        given = [ctypes.c_void_p(x.data_ptr()), table(x.stride())]
        into = [ctypes.c_void_p(y.data_ptr()), table(y.stride())]
        return fn(*given, *into, table(x.shape), x.element_size(), None)

    run.fn = fn
    return run


@pytest.mark.parametrize("dtype", [torch.complex64, torch.int32])
def test_places_out_of_a_volume_and_back(turned, dtype):
    coils, volume, first, size = 3, (5, 70, 40), 3, 33
    whole = torch.arange(coils * 14000).to(dtype).reshape(coils, *volume)
    few = whole.permute(0, 3, 1, 2).narrow(1, first, size)
    room = torch.zeros(few.shape, dtype=dtype)
    assert turned(few, room) == 0
    assert torch.equal(room, few)
    back = torch.zeros_like(whole)
    assert turned(room, back.permute(0, 3, 1, 2).narrow(1, first, size)) == 0
    assert torch.equal(back.narrow(3, first, size), whole.narrow(3, first, size))
    assert back.count_nonzero() <= room.numel()


def test_what_it_leaves_alone(turned):
    x = torch.zeros(2, 3, 4, 5, dtype=torch.complex64)
    assert turned(x, x.clone()) == 1
    assert turned(x.to(torch.complex128), x.permute(3, 1, 2, 0)) == 1


@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32, torch.bfloat16])
def test_a_tensor_in_one_piece(turned, dtype):
    """``_layout.by_squares``, whatever axis comes last; numbers in two parts too."""
    fn = turned.fn
    x = torch.randn(2, 9, 33, 40).to(dtype)
    pairs = torch.randn(2, 9, 33, 40, 2).to(dtype)
    for order in [(0, 3, 1, 2), (3, 0, 1, 2), (3, 2, 1, 0)]:
        given = [x.permute(order), x.permute(order)[1:], x[0].permute(2, 0, 1)]
        for y in (*given, pairs.permute(*order, 4)):
            made = _layout.by_squares(fn, y, None)
            assert made is None or torch.equal(made, y.contiguous())
    y = (
        pairs.permute(0, 3, 1, 2, 4)
        if dtype == torch.bfloat16
        else x.permute(3, 0, 1, 2)
    )
    assert _layout.by_squares(fn, y, None) is not None
