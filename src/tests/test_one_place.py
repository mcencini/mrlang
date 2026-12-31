"""A product cut at one place of an axis that no factor joins (runtime/common/cut.h)."""

import ctypes

import mrlang as mr
import pytest
import torch
from mrlang import _composed
from mrlang._linop import FFT, Diagonal, Mix, RealPart

CPU = torch.device("cpu")


def _complex(shape, g):
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def _product(seed: int):
    """A normal operator whose places along the first axis are apart."""
    g = torch.Generator().manual_seed(seed)

    def some(low, high):
        return int(torch.randint(low, high, (1,), generator=g))

    places = some(2, 7)
    plane = 2 * some(4, 13), 2 * some(4, 13) + some(0, 2)
    lead = (some(2, 4),) if some(0, 2) else ()
    image = (places, *lead, *plane)
    coils = some(1, 5)
    full = (coils, *image)
    parts = []
    if some(0, 2):
        parts.append(RealPart(image, places))
    if some(0, 2):  # a weight of the image, along some of its axes
        shape = [n if some(0, 2) else 1 for n in image]
        parts.append(Diagonal(_complex(shape, g), image))
    maps = _complex((coils, places, *plane), g)
    parts.append(mr.Coils(maps, image) if not lead else _shared(maps, image))
    axes = (-2, -1) if some(0, 2) else (-1,)
    parts.append(FFT(full, axes=axes, centred=bool(some(0, 2))))
    if lead and some(0, 2):
        n = lead[0] * (lead[0] + 1) // 2
        middle = Mix(_complex((n, *plane), g), full, axis=2, packed=True)
    else:  # alike along the places, or with a pattern for each
        shape = (places if some(0, 2) else 1, *[1] * len(lead), *plane)
        middle = Diagonal(torch.rand(shape, generator=g), full)
    right = parts[0]
    for f in parts[1:]:
        right = f @ right
    return right.H @ middle @ right, _complex(image, g)


def _shared(maps, image):
    from mrlang._layout import _Placed

    return _Placed(maps[:, :, None], image, False)


@pytest.mark.parametrize("seed", range(60))
def test_every_place_alone_is_the_product_there(seed):
    op, x = _product(seed)
    passes = _composed.composed(op, CPU)
    if not isinstance(passes, _composed.Composed):
        pytest.skip(passes)
    cut = passes.by_places()
    assert cut is not None
    entry, words, slot, moves, scattered, _ = cut
    assert slot == 2 and scattered is None
    want = torch.zeros_like(x)
    passes._apply_native(x, want)
    y = torch.zeros_like(x)
    fn = ctypes.cast(entry, ctypes.c_void_p).value
    call = ctypes.CFUNCTYPE(
        ctypes.c_int, *[ctypes.c_void_p] * 4, *[ctypes.c_int64] * 10
    )
    for k in range(op.ishape[0]):
        told = [
            w + k * step if w else 0
            for w, step in zip(words[7:], moves[7:], strict=True)
        ]
        at = [t.data_ptr() + k * moves[0] for t in (x, y)]
        assert not call(fn)(at[0], None, at[1], None, 1, *words[5:7], *told)
    assert (y - want).norm() <= 2e-6 * want.norm()


def test_axes_that_are_joined_are_not_cut():
    g = torch.Generator().manual_seed(1)
    image = (4, 16, 16)
    C = mr.Coils(_complex((3, *image), g), image)
    F = FFT((3, *image), axes=(-3, -2, -1))
    M = Diagonal(torch.rand(image, generator=g), (3, *image))
    passes = _composed.composed(C.H @ F.H @ M @ F @ C, CPU)
    if not isinstance(passes, _composed.Composed):
        pytest.skip(passes)
    assert passes.by_places() is None
