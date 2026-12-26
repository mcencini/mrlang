"""The kernels of echo trains with a field map for a card (LowerEchoes.cpp), their
blocks of threads run by NumPy."""

import blocks_on_host
import numpy as np
import pytest
import torch
from mrlang import _compile, _line_times, _runtime
from mrlang._apply import _run
from mrlang._linop import RealPairs

OPT = _compile._ROOT / "build" / "compiler" / "mrlang-opt"
pytestmark = pytest.mark.skipif(
    not (OPT.exists() and _runtime.jit_enabled()), reason="needs the compiler"
)


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def trains(coils, nz, ny, nx, step=1, start=0, folded=True):
    """An echo train as a card has it and as a processor has it."""
    y, z = torch.arange(start, ny, step), torch.arange(nz)[:, None]
    weights = torch.ones(nz, len(y))
    if folded:
        weights = ((z - torch.arange(len(y))) % nz == 0).float()
    field = 60 * torch.rand(nz, ny, nx) - 20
    given = field, (y - ny // 2) * 4e-4, y, weights, False
    own = _line_times.Lines(cplx(coils, nz, ny, nx), *given)
    return own._as_train(whole=False), own._as_train(whole=True)


def off(got, want):
    return float((got - want).norm() / want.norm())


@pytest.mark.parametrize(
    "coils, nz, ny, nx, step, folded",
    [
        (4, 1, 32, 8, 1, True),
        (3, 2, 40, 9, 1, True),  # places beyond the last block's
        (7, 2, 64, 5, 2, True),  # more coils than a launch has
        (2, 3, 24, 8, 1, False),  # partitions side by side
        (1, 1, 24, 8, 3, True),  # one run
        (4, 1, 264, 8, 1, True),  # more runs than a block has room for
        (5, 2, 162, 3, 1, True),
    ],
)
def test_a_card_has_the_train_of_a_processor(coils, nz, ny, nx, step, folded):
    card, host = trains(coils, nz, ny, nx, step, folded=folded)
    x = cplx(nz, ny, nx, seed=1)
    made = blocks_on_host.program(card.normal)
    assert off(blocks_on_host.applied(made, x, x.shape), _run(host.normal, x)) < 2e-6
    # To the lines and back, with nothing in between.
    there = blocks_on_host.program(card.there)
    lines = blocks_on_host.applied(there, x, card.there.oshape)
    back = blocks_on_host.program(card.back)
    twice = blocks_on_host.applied(back, lines, x.shape)
    assert off(twice, _run(host.normal, x)) < 2e-6
    y = cplx(*card.back.ishape, seed=2)
    some = torch.vdot(lines.flatten(), y.flatten())
    other = torch.vdot(x.flatten(), blocks_on_host.applied(back, y, x.shape).flatten())
    assert abs(some - other) < 1e-5 * lines.norm() * y.norm()


@pytest.mark.parametrize("known", [False, True])
def test_real_images_go_through_a_long_train(known):
    card, host = trains(4, 1, 248, 8)
    phase = torch.polar(torch.ones(1, 248, 8), torch.rand(1, 248, 8)) if known else None
    R = RealPairs((1, 248, 8), phase)
    x = cplx(1, 248, 4, seed=1)
    made = blocks_on_host.program(R.H @ card.normal @ R)
    want = _run(R.H, _run(host.normal, _run(R, x)))
    assert off(blocks_on_host.applied(made, x, x.shape), want) < 2e-6
    assert len(made.launches) == 2


def test_no_train_asks_for_more_shared_memory_than_a_block_may_have():
    """``Program`` raises where a launch does."""
    card, _ = trains(1, 1, 16, 8)
    made = blocks_on_host.program(card.normal)
    made.dry = True
    for coils in (*range(1, 14), 16, 20, 24, 32, 64):
        for runs in (*range(1, 65), 100, 128):
            shapes = {0: (coils, 1, 16, 8), 2: (runs, 3), 3: (runs, 8)}
            given = [
                np.zeros(shapes.get(i, np.shape(v)), v.dtype) if np.ndim(v) else v
                for i, v in enumerate(made.given)
            ]
            made.launches.clear()
            made(np.zeros((1, 16, 8), "c8"), *given, None)
            assert all(2 <= n["threads"][1] <= 64 for n in made.launches)
