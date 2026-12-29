"""The card's kernel for signal equations (runtime/cuda/formula.cu) on the host."""

import ctypes

import card_on_host
import pytest
import torch
from mrlang import _formula


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    lib = card_on_host.library("formula", tmp_path_factory.mktemp("formula"))
    lib.mrlang_cuda_formula.argtypes = [ctypes.c_void_p] * 6

    def call(program, task, device):
        steps, ports = program.tables
        room = torch.empty(_formula.room(program), dtype=torch.uint8)
        given = steps.data_ptr(), ports.data_ptr(), program.sizes, ctypes.byref(task)
        assert not lib.mrlang_cuda_formula(*given, room.data_ptr(), None)

    lib.mrlang_cuda_formula_most.argtypes = [ctypes.c_int64]
    call.most = lib.mrlang_cuda_formula_most
    return call
