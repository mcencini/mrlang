"""The tables the frontend makes for the rules against their definition.

What the rules make of a lattice is checked with the tables of denotation.py
(test_denotation.py).  Here those of ``mrlang._lattice``, which are what runs, are
the same numbers, and what it says of a lattice is true.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch
from denotation import Lattice, Slices, mix

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))
from mrlang import _lattice  # noqa: E402
from mrlang._beside import _joint  # noqa: E402
from mrlang._linop import Mix, as_given  # noqa: E402


def _same(fold, tables, axis):
    to, onto, phases = tables
    assert fold.axis == axis and fold.partial == bool((to < 0).any())
    np.testing.assert_array_equal(fold.onto.numpy(), onto)
    np.testing.assert_allclose(fold.phases.numpy(), phases, atol=2e-6)
    # Which of the places that fall together comes first is free.
    mine, theirs = (np.sort(_flat(t), axis=0) for t in (fold.to_places.numpy(), to))
    np.testing.assert_array_equal(mine, theirs)


def _flat(to):
    """The places as one number each, negative for none."""
    return np.where(to[..., 0] < 0, -1, to[..., 0] * 10**4 + to[..., -1])


@pytest.mark.parametrize("seed", range(200))
def test_the_folds_of_a_lattice(seed):
    rng = np.random.default_rng(seed)
    (m1, m2, p, spacing), turned = rng.integers(1, 6, size=4), rng.random() < 0.5
    single = rng.random() < 0.2
    if single:
        m1, spacing, turned = 1, 1, False
    values = rng.choice([-1.5, 0.0, 0.5, 1.0, 2.0], size=(m1, m2))
    values = values[:1] if rng.random() < 0.3 else values
    values = np.broadcast_to(values[:, :1] if rng.random() < 0.3 else values, (m1, m2))
    start, step, first = (int(rng.integers(n)) for n in (spacing, spacing, p))
    grid = int(m1 * spacing), int(m2 * p)
    axes = (None, 1) if single else (2, 1) if turned else (1, 2)
    found = _lattice.Lattice(
        *(grid, int(spacing), start, step, int(p), first),
        torch.tensor(values.copy(), dtype=torch.float32),
    )
    sizes = grid[1:] if single else grid[::-1] if turned else grid
    made = _lattice._Regular(found, (2, *sizes, 3), axes)
    other = -1 if single else axes[0]
    meant = Lattice(*(grid, spacing, start, step, p, first, values), other, axes[1], 1)

    # What _rewrite.folded says of it.
    flags = meant.flags
    assert found.varies == (flags["other_varies"], flags["lines_vary"])
    assert found.together == flags["together"]
    assert (found.step != 0) == flags["shifted"]

    short = tuple(np.shape(meant.held())[:-1])
    held = made.held((2, *short, 3)).weights[..., :1]
    np.testing.assert_array_equal(held, meant.held())
    _same(made.part("samples", False), meant.places("samples", False), min(1, axes[1]))
    _same(made.part("lines", False), meant.places("lines", False), axes[1])
    if flags["together"]:
        _same(made.part("both", False), meant.places("both", False), 1)
    if not single:
        rooted = not flags["other_varies"] and not flags["negative"]
        for weighted in {False, rooted}:
            _same(made.part("other", weighted), meant.places("other", weighted), 1)


@pytest.mark.parametrize("seed", range(100))
def test_a_pattern_is_read_as_what_it_is(seed):
    """The lattice that is found, written on the grid, is the pattern."""
    rng = np.random.default_rng(seed)
    m1, m2, p, spacing = (int(n) for n in rng.integers(1, 6, size=4))
    weights = rng.choice([0.0, -1.0, 1.0, 2.0], size=(m1, m2), p=[0.1, 0.1, 0.5, 0.3])
    start, step = (int(n) for n in rng.integers(spacing, size=2))
    grid = m1 * spacing, m2 * p
    given = Lattice(
        *(grid, spacing, start, step, p, int(rng.integers(p)), weights, 0, 1, 0)
    ).pattern()
    found = _lattice.read(torch.tensor(given, dtype=torch.float32))
    if found is None:  # it needs every sample, or there is none
        assert spacing * p == 1 or not given.any() or (weights == 0).any()
        return
    assert found.fold > 1
    if (weights != 0).all():  # and there is no coarser one than it was made of
        assert found.fold == spacing * p
    of = (getattr(found, k) for k in ("spacing", "start", "step", "p", "first"))
    read = Lattice(grid, *of, found.weights.numpy(), 0, 1, 0)
    np.testing.assert_array_equal(read.pattern(), given)


@pytest.mark.parametrize("seed", range(100))
def test_the_folds_of_slices_excited_together(seed):
    rng = np.random.default_rng(seed)
    count, m, p = (int(n) for n in rng.integers((2, 2, 1), (5, 9, 5)))
    first, whole = int(rng.integers(p)), rng.random() < 0.7
    if m * p == 1 or p == 1:
        p = 2
    phases = rng.random(count)
    if whole:
        moves, size = rng.integers(-3, 4, size=count), rng.uniform(0.5, 2, m)
        size = size[:1].repeat(m) if rng.random() < 0.5 else size
        turned = np.exp(2j * np.pi * (np.outer(moves, np.arange(m)) / m))
        rows = np.exp(2j * np.pi * phases)[:, None] * size * turned
    else:
        rows = rng.normal(size=(count, m)) + 1j * rng.normal(size=(count, m))
    n, shape = m * p, (2, count, m * p, 3)
    w = torch.zeros(count, n, dtype=torch.complex64)
    w[:, first::p] = torch.tensor(rows, dtype=torch.complex64)
    found = _lattice.read((w != 0).any(0)[None].float())
    made = _lattice._Bands(w, found, shape, 1)
    assert found.p == p and made.moved == whole or m < 3  # of two lines all are even
    if not made.moved:
        meant = Slices(n, p, first, rows, 1)
    else:
        size, starts = (v.numpy() for v in made.size)
        meant = Slices(n, p, first, rows, 1, made.shift.numpy(), starts, size)
        turned = np.exp(2j * np.pi * np.outer(meant.moves, np.arange(m)) / m)
        np.testing.assert_allclose(starts[:, None] * size * turned, rows, atol=1e-4)
        assert made.even == bool((size == size[0]).all())
        _same(made.part("both", False), meant.places("both", False), 1)
        if made.even:
            _same(made.part("both", True), meant.places("both", True), 1)
        held = made.held((2, 1, m, 3)).weights[..., :1].numpy()
        np.testing.assert_allclose(held, meant.held(), rtol=1e-6)
    _same(made.part("lines", False), meant.places("lines", False), 2)
    _same(made.part("bands", False), meant.places("bands", False), 1)
    _same(made.part("samples", False), meant.places("samples", False), 1)


def test_a_basis_over_terms_and_coefficients_is_the_sum_of_the_terms():
    """What `SumIntoSamples` says becomes one matrix, `_beside._joint` makes: weights of
    each term on any of the last axes, a basis that may vary along the samples."""
    rng = np.random.default_rng(0)

    def noise(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def apply(op, x):
        return mix(as_given(op).numpy(), op.axis, False).there(x)

    for _ in range(300):
        lead, rest = (tuple(rng.integers(1, 5, rng.integers(a, 3))) for a in (0, 1))
        frames, count, many = (int(n) for n in rng.integers(1, 5, size=3))
        along = rest[int(rng.integers(len(rest) + 1)) :]
        basis = torch.from_numpy(noise(frames, count, *along)).to(torch.complex64)
        B = Mix(basis, tuple(map(int, (*lead, count, *rest))), axis=len(lead))
        behind = (frames, *rest)[int(rng.integers(len(rest) + 1)) :]
        by = noise(many, *(int(n) if rng.random() < 0.6 else 1 for n in behind))
        by = by.astype(np.complex64)
        x = noise(many, *lead, count, *rest)
        want = sum(w * apply(B, one) for w, one in zip(by, x, strict=True))
        made = _joint(B, torch.from_numpy(by))
        got = apply(made, np.concatenate(list(x), len(lead)))
        np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())
