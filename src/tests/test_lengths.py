"""Lengths that no line kernel of the card transforms, such as 164 = 4 x 41: what they
cost in the library's transform, and the longer grid that takes its place."""

import mrlang as mr
import pytest
import torch
from mrlang import _choices, _cost, _layout, _runtime, _stream

CARD = torch.device("cuda")


@pytest.fixture(autouse=True)
def on_an_a40(monkeypatch):
    if _runtime.lines() is None:
        pytest.skip("no line kernels for a card are installed")
    raw = _choices._known()["MACHINES"]["NVIDIA A40"]
    monkeypatch.setattr(_choices, "machine", lambda _: _choices._reached(raw, "cuda"))
    monkeypatch.setattr(_stream, "available", lambda _: 40 << 30)
    monkeypatch.setattr(_choices, "name", lambda _: "NVIDIA A40|of a test")


def normal(shape, flat=False):
    """8 coils with a random pattern, one for all slices where they are ``flat``."""
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(8, *shape, dtype=torch.complex64, generator=g)
    mask = torch.rand(*shape, generator=g) > 0.5
    N = mr.Sense(maps, mask=mask[:1].expand(shape) if flat else mask).N
    return _layout._flat(N, axes=(0,)).normal() if flat else N


def spent(op, way):
    return 1e3 * _choices.predicted(op, way, CARD)


@pytest.mark.parametrize(
    "shape, flat, plain",
    [
        ((160, 160, 160), False, 9.58),
        ((164, 160, 160), False, 11.55),
        ((164, 164, 164), False, 16.38),
        ((134, 134, 134), False, 8.97),
        ((135, 135, 135), False, 5.95),
        ((40, 255, 255), True, 6.30),
        ((40, 262, 256), True, 5.60),
    ],
)
def test_the_library_takes_as_long_as_was_measured(shape, flat, plain):
    """On an A40, bench/odd_lengths.py."""
    assert spent(normal(shape, flat), "plain") == pytest.approx(plain, rel=0.12)


@pytest.mark.parametrize(
    "shape, flat, long",
    [
        ((40, 255, 255), True, (512, 512)),  # ms on an A40: 4.3 for 6.3
        ((160, 160, 164), False, (160, 336)),  # 8.2 for 10.2
        ((164, 160, 160), False, None),  # 11.8 for 10.2
        ((134, 134, 134), False, None),  # 14 for 8.4
        ((40, 256, 256), True, None),  # line kernels take it
        # In the cache: 4.8 for 5.8, 1.7 for 2.2, 1.6 for 2.8, 4.6 for 6.4.
        ((40, 262, 256), True, (576, 256)),
        ((40, 164, 160), True, (336, 160)),
        ((40, 164, 164), True, (336, 336)),
        ((40, 298, 256), True, (640, 256)),
        ((40, 410, 400), True, None),  # not in it: 15.3 for 12.3
        ((160, 164, 160), False, None),  # 10.6 for 10.3
        ((64, 262, 256), False, None),  # 11.6 for 11.4
    ],
)
def test_a_longer_grid_only_where_it_is_faster(shape, flat, long):
    made = _layout.longer(normal(shape, flat), CARD)
    assert (None if made is None else made._factors()[2].ishape[-2:]) == long


@pytest.mark.parametrize("shape, flat", [((3, 51, 34), True), ((6, 10, 41), False)])
def test_the_longer_grid_is_the_same_circulant(shape, flat, monkeypatch):
    monkeypatch.setattr(_layout, "LONGER", 1e9)
    N = normal(shape, flat)
    made = _layout.longer(N, CARD)
    x = torch.randn(shape, dtype=torch.complex64)
    assert made is not None and (made(x) - N(x)).norm() < 1e-6 * N(x).norm()


def test_a_line_kernel_is_no_choice_for_lengths_it_hands_over():
    ways = "plain", "lines", "callbacks"
    pick = lambda shape: _choices.kernel_of(  # noqa: E731
        normal(shape, True), "mri", None, CARD, ways
    )
    assert pick((40, 256, 256)) == "lines"
    assert pick((40, 262, 262)) == "callbacks"  # 5.7 ms, 6.3 plain
    assert pick((4, 192, 80)) == pick((4, 192, 82)) == "plain"  # 0.09 ms for 0.16


@pytest.mark.parametrize(
    "shape, flat, plain",
    [  # ms on an A40, plain and callbacks
        ((40, 262, 262), True, False),  # 7.9 and 5.7
        ((40, 238, 238), True, False),  # 8.3 and 2.2
        ((164, 164, 164), False, False),  # 18.5 and 14.7
        ((134, 134, 134), False, False),  # 10.3 and 8.4
        ((40, 255, 255), True, True),  # 8.2 and 11.1
        ((40, 261, 261), True, True),  # 10.0 and 11.5
    ],
)
def test_callbacks_lose_at_odd_lengths_with_a_large_prime(shape, flat, plain):
    N = normal(shape, flat)
    assert (spent(N, "plain") < spent(N, "callbacks")) == plain


def test_many_coils_leave_the_readout_out_sooner():
    assert _cost.columned(8, (64, 64, 80), True)  # 0.43 ms for 0.63
    assert not _cost.columned(2, (128, 96, 64), True)  # 0.42 for 0.40


def test_native_padding_uses_lengths_taken_by_the_linked_transform():
    for need in range(1, 1025):
        n = _runtime.line_length(need)
        assert need <= n <= 1024 and _runtime.transforms(n)
    assert _runtime.line_length(1025) == 0
    assert _runtime.line_grid((164, 255, 160), (False, False, True)) == (336, 512, 160)
