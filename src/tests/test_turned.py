"""Copies that turn the fastest axis (k_turned in runtime/cuda/solvers.cu), on the CPU."""

import ctypes

import card_on_host
import pytest
import torch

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

    def run(x, y):
        given = [ctypes.c_void_p(x.data_ptr()), table(x.stride())]
        into = [ctypes.c_void_p(y.data_ptr()), table(y.stride())]
        return fn(*given, *into, table(x.shape), x.element_size(), None)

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
    assert turned(x.double().to(torch.complex128), x.permute(3, 1, 2, 0)) == 1
