"""Copies that turn the fastest axis (runtime/cuda/lines/turned.cuh), on the CPU."""

import contextlib
import ctypes
import math
import threading
from types import SimpleNamespace

import card_on_host
import mrlang as mr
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
    ints = ctypes.POINTER(ctypes.c_int64)
    lib.mrlang_cuda_turned_within.argtypes = [
        *(ctypes.c_void_p, ctypes.c_int64, ints, ints, ints),
        *(ctypes.c_int, ctypes.c_int, ctypes.c_void_p),
        *(ctypes.POINTER(ctypes.c_int), ctypes.c_void_p),
    ]
    run.lib = lib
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


@pytest.fixture
def lends(turned, monkeypatch):
    """The parts of ``_layout.Lending`` that need a card, on the CPU."""
    lib = turned.lib
    monkeypatch.setattr(_layout._runtime, "solver_library", lambda kind: lib)
    monkeypatch.setattr(_layout, "_whole", lambda x: x.is_contiguous())
    here = SimpleNamespace(cuda_stream=None)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d: here)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *d: None)
    # A thread that an earlier test left behind is not one that may read the maps.
    alive, older = threading.enumerate, threading.enumerate()
    now = lambda: [t for t in alive() if t not in older]  # noqa: E731
    monkeypatch.setattr(threading, "enumerate", now)


@pytest.mark.parametrize("coils", [1, 2, 5])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.bfloat16])
def test_maps_turned_where_they_lie(lends, coils, dtype):
    shape = coils, 5, 70, 40
    maps = torch.arange(math.prod(shape) * 2).to(torch.int32)
    if dtype == torch.bfloat16:
        maps = maps.to(torch.int16).view(dtype).view(*shape, 2)
        image = torch.arange(14000).to(torch.complex64).view(shape[1:])
    else:
        maps = maps.view(torch.float32).view(*shape, 2)
        maps = torch.view_as_complex(maps).contiguous()
        image = maps[0].clone()
    bits = {torch.complex64: torch.int64, torch.bfloat16: torch.int16}[dtype]
    maps, before = maps.clone(), maps.clone().view(bits)
    b, order = image.clone(), (2, 0, 1)
    with pytest.raises(KeyboardInterrupt), _layout.Lending((), [b, b]) as lend:
        got = lend.maps(maps, order)
        assert got.data_ptr() == maps.data_ptr()
        want = before.permute(0, 3, 1, 2, *([4] if maps.dim() == 5 else []))
        # The coils go round by one, which no sum over them sees.
        assert torch.equal(got.view(bits), want.roll(-1, 0))
        there = lend.image(b, order)
        assert there.data_ptr() == b.data_ptr()
        assert torch.equal(there, image.permute(order))
        assert lend.image(b, order).data_ptr() == b.data_ptr()  # and not once more
        assert lend.image(torch.ones(shape[1:]), order) is None  # not given
        raise KeyboardInterrupt
    assert torch.equal(maps.view(bits), before) and torch.equal(b, image)


def test_nothing_is_lent_that_somebody_may_look_at(lends):
    maps = torch.randn(3, 4, 50, 40, dtype=torch.complex64)
    order, b = (2, 0, 1), torch.randn(4, 50, 40, dtype=torch.complex64)

    def asked(*given, maps=maps):
        with _layout.Lending(*given) as lend:
            return lend.maps(maps, order) is not None

    wavelet = mr.priors.Wavelet((0, 1, 2), 0.1)
    assert asked([wavelet], [b])
    assert not asked([wavelet], [b], print)  # a monitor
    assert not asked([lambda x, t: x], [b])  # a function of the caller
    assert not asked([wavelet], [maps[1]])  # the data are among the maps
    with mr.memory(lend=False):
        assert not asked([wavelet], [b])
    stop = threading.Event()
    other = threading.Thread(target=stop.wait)
    other.start()
    assert not asked([wavelet], [b])
    stop.set()
    other.join()
    assert asked([wavelet], [b])
    # Two images that share some of their memory, but are not one.
    both = torch.randn(8, 50, 40, dtype=torch.complex64)
    kept = both.clone()
    with _layout.Lending((), [both[:4], both[2:6]]) as lend:
        lend.maps(maps, order)
        assert lend.image(both[:4], order) is None
    assert torch.equal(both, kept)


def test_unaligned_pairs_and_logical_values():
    def forbidden(*args):
        pytest.fail("raw copy would read the wrong values")

    x = torch.empty(9 * 33 * 5 + 2, dtype=torch.bfloat16)
    for offset, pitch in [(1, 4), (0, 5)]:
        y = x.as_strided((9, 33, 2), (pitch, 9 * pitch, 1), offset)
        assert _layout.by_squares(forbidden, y, None) is None
    z = torch.randn(5, 6, dtype=torch.complex64).T
    for v in (z.conj(), torch._neg_view(z), z[:0]):
        assert _layout.by_squares(forbidden, v, None) is None


def test_split_cycles():
    from itertools import permutations

    from mrlang._call import extension

    cycles = extension().split_cycles
    for bad in ((-1,), (1,), (1, 1), (0, 1, 3)):
        assert not cycles(bad)
    for sources in permutations(range(7)):
        result = list(range(7))
        for cycle in cycles(sources):
            saved = result[cycle[0]]
            for dst, src in zip(cycle, cycle[1:], strict=False):
                result[dst] = result[src]
            result[cycle[-1]] = saved
        assert tuple(result) == sources


def test_unrepresentable_launch_is_refused(turned):
    # No allocation or dereference. The launcher must refuse before narrowing.
    for shape in [(1, 1, 2**37 + 1, 4), (2**32, 2**32, 4, 8)]:
        assert (
            turned.fn(
                None,
                table([16, 16, 1, 4]),
                None,
                table([16, 16, 4, 1]),
                table(shape),
                4,
                None,
            )
            == 1
        )
