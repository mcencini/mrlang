"""The loop over slabs (runtime/python/walk.h) without a card: its driver is one that
puts off everything and then does it in any order that the events allow."""

import ctypes
import random

import mrlang as mr
import pytest
import torch
from mrlang import _call

C = ctypes.CFUNCTYPE
P, S, INT = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
MAIN, COPIES = 1, 2


class Card:
    """Streams as lists of work, events as marks in them."""

    def __init__(self, seed: int) -> None:
        self.streams, self.random = {MAIN: [], COPIES: []}, random.Random(seed)
        self.done, self.records, self.made, self.copied = set(), {}, 0, 0
        functions = (
            C(INT, ctypes.POINTER(P), ctypes.c_uint)(self.create),
            C(INT, P)(lambda e: 0),
            C(INT, P, P)(self.record),
            C(INT, P, P, ctypes.c_uint)(self.wait),
            C(INT, P)(lambda e: self.until(lambda: self.records[e] in self.done)),
            C(INT, P)(lambda s: self.until(lambda: not self.streams[s])),
            C(INT, P, P, S, P)(self.copy),
            C(INT, P, P, S, P)(self.copy),
        )
        self.held = functions
        self.driver = tuple(ctypes.cast(f, P).value for f in functions)

    def create(self, to, _flags):
        self.made += 1
        to[0] = self.made
        return 0

    def record(self, e, stream):
        # Each time an event is recorded it is another mark.
        self.records[e] = mark = (e, self.random.random())
        self.streams[stream].append((None, lambda: self.done.add(mark)))
        return 0

    def wait(self, stream, e, _flags):
        self.streams[stream].append((self.records[e], lambda: None))
        return 0

    def copy(self, to, at, n, stream):
        self.copied += n
        self.streams[stream].append((None, lambda: ctypes.memmove(to, at, n)))
        return 0

    def until(self, enough):
        while not enough():
            able = [q for q in self.streams.values() if q]
            able = [q for q in able if q[0][0] is None or q[0][0] in self.done]
            self.random.choice(able).pop(0)[1]()
        return 0


@pytest.mark.skipif(_call.extension() is None, reason="without the extension")
@pytest.mark.parametrize("host", [True, False])
@pytest.mark.parametrize("summed", [True, False])
@pytest.mark.parametrize("two", [True, False])
@pytest.mark.parametrize("given", [True, False])
def test_slabs_are_right_in_any_order_the_events_allow(two, summed, given, host):
    """``given``: the input is on the host as well as the weights; ``host``: the
    answer goes there."""
    if summed and host:
        pytest.skip("a sum is made on the card")
    count, slab = 11, 2
    slabs = -(-count // slab)
    for seed in range(40):
        card = Card(seed)
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(count, 3, dtype=torch.complex64, generator=g)
        walk = _call.extension().Walk(
            slabs, slab, count, True, COPIES if two else None, card.driver
        )
        buffers = 2 if two else 1
        places = tuple(
            tuple(
                torch.full((slab, 3), float("nan"), dtype=torch.complex64)
                for _ in range(1 + given)
            )
            for _ in range(buffers)
        )

        def run(k, x, out, add, w=w, places=places, card=card, buffers=buffers):
            here = places[k % buffers][0][: len(x)]
            shape = (3,) if summed else x.shape
            y = torch.empty(shape, dtype=x.dtype) if out is None else out

            def work():
                made = here * x
                made = made.sum(0) if summed else made
                y.add_(made) if add else y.copy_(made)

            card.streams[MAIN].append((None, work))
            return y

        for turn in range(3):
            x = torch.randn(count, 3, dtype=torch.complex64, generator=g)
            if turn == 2:
                w.mul_(2)  # `mark` says so
            out = None if summed else torch.empty_like(x)
            before = card.copied
            y = walk.run(
                x,
                out,
                None,
                None,
                host,
                (w, x) if given else (w,),
                places,
                [None] * slabs,
                run,
                turn // 2,
                MAIN,
            )
            card.until(lambda: not card.streams[MAIN])  # noqa: B023
            want = w * x
            want = want.sum(0) if summed else want
            assert (y - want).norm() <= 1e-6 * want.norm()
            assert not host or y is out
            if not given and not host:
                # The slabs a walk ended with are there when the next one starts.
                saved = (buffers * slab - (1 if two else 1)) * 24
                again = card.copied - before
                assert again == w.nbytes - (saved if turn == 1 else 0)


def test_what_a_slab_says_is_what_is_raised():
    walk = _call.extension().Walk(2, 1, 2, True, None, ())

    def slab(*_):
        raise KeyError("here")

    x = torch.ones(2, 3, dtype=torch.complex64)
    with pytest.raises(KeyError, match="here"):
        walk.run(x, None, None, None, False, (), (), [None] * 2, slab, 0, None)


def test_slabs_that_have_run_run_without_python():
    """From the second application on no slab asks Python, and an operator that is
    dropped goes at once with all it holds."""
    import weakref

    from mrlang import _stream

    maps = torch.randn(6, 8, 10, 12, dtype=torch.complex64)
    x = torch.randn(8, 10, 12, dtype=torch.complex64)
    E = mr.Sense(maps, x.shape, mask=torch.rand(x.shape) > 0.5)
    A = E.N
    want = A(x)
    with mr.memory(slab=2):
        assert torch.allclose(A(x), want, atol=1e-5)
        split = _stream.find_split(A)
        kept = next(v[2] for k, v in split.cache.items() if k[0] == "stage")
        assert all(launch is not None for launch in kept["launches"])
        assert torch.allclose(A(x), want, atol=1e-5)
    seen = weakref.ref(maps)
    del A, E, split, kept, maps
    import gc

    gc.collect()
    assert seen() is None


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("past", [False, True])
@pytest.mark.parametrize("n", [1, 7, 33])
def test_lines_of_frames_come_together(n, past, threads):
    """At any address, as frames of a file need not begin at a multiple of 16."""
    y = torch.randn(3, 20, n, 2)
    rows = torch.tensor([0, 1, 5, 11, 19])
    into = torch.full((3 * 5 * n * 2 + 3,), 7.0)
    _call.extension().gather(
        tuple(part.data_ptr() for part in y),
        rows,
        5,
        8 * n,
        into.data_ptr() + 4,
        threads,
        past,
    )
    assert torch.equal(into[1:-2], y[:, rows].flatten())
    assert (into[0], *into[-2:]) == (7, 7, 7)
