"""Coil maps that the passes make from k-space kernels where they read or write the
image (``Factor::EXPANDED``, runtime/cuda/lines/expand.cuh), against the maps written
out.  Weights that are given anyway take the other ways, which are tested with them."""

import os
import random
import subprocess
import sys

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _composed
from mrlang._linop import Multiply, _Adjoint
from test_composed import REFUSED, _checked, _coils_that_fold, _plain, drawn
from test_plans import ELIGIBLE, NOT_COMPILED, _normal, _plans, planner  # noqa: F401

NOT_MADE = "weights that are made where they are used"

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")


@pytest.fixture(autouse=True)
def _never_whole(monkeypatch):
    """However small all maps together are."""
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)


@pytest.fixture(scope="module")
def passes(tmp_path_factory):
    return card_on_host.for_processor(tmp_path_factory.mktemp("made"), "any")


def coils_of(r, g, coils: int, image: tuple, axes: int):
    """Coils with random kernels over the last ``axes``."""
    size = [r.randint(1, min(n, 9)) for n in image[-axes:]]
    kernels = torch.randn(coils, *size, dtype=torch.complex64, generator=g)
    scale = 0.5 + torch.rand(image[-axes:], generator=g) if r.random() < 0.3 else None
    return mr.CoilKernels(kernels, image, r.choice([1.0, 1.0, 2.0]), scale)


def from_kernels(factors: list, seed: int, axes: int) -> tuple[list, int]:
    """The product with such coils wherever it had some, and how many."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    ours, out = {}, []
    for f in factors:
        op, adjoint = _plain(f)
        image = op.ishape if isinstance(op, Multiply) else ()
        if axes <= len(image) <= axes + 1 == len(op.oshape) - len(image) + axes:
            if id(op.weights) not in ours:
                ours[id(op.weights)] = coils_of(r, g, op.oshape[0], tuple(image), axes)
            f = _Adjoint(ours[id(op.weights)]) if adjoint else ours[id(op.weights)]
        out.append(f)
    return out, len(ours)


@pytest.mark.parametrize("some", range(4))
def test_random_products_with_coils(some, passes, monkeypatch):
    tried, refused = 0, []
    for seed in range(some, 600, 4):
        axes = random.Random(seed).choice([1, 2, 2, 3, 3])  # as ``drawn`` begins
        factors = drawn(seed, 24, odd=seed % 3 == 0)
        factors, coils = from_kernels(factors, seed, axes)
        if coils:
            tried += 1
            why = _checked(seed, passes, monkeypatch, factors=factors)
            refused += [why] if why else []
    assert set(refused) <= set(REFUSED), refused
    assert tried > 25 and len(refused) < tried / 2, (tried, refused)


@pytest.mark.parametrize("some", range(4))
def test_random_folds_of_coils(some, passes, monkeypatch):
    for seed in range(some, 200, 4):
        factors, coils = from_kernels(_coils_that_fold(seed, 24), seed, 3)
        assert coils == 1
        assert _checked(seed, passes, monkeypatch, factors=factors) is None, seed


@pytest.mark.parametrize("n", [(5,), (12, 1), (1, 16, 12), (15, 20, 18), (2, 30, 32)])
def test_all_of_a_volume_with_kernels_as_large_as_it(n, passes, monkeypatch):
    """One place, one sample, every sample there is."""
    for size in ((1,) * len(n), n, tuple((m + 1) // 2 for m in n)):
        kernels = torch.randn(3, *size, dtype=torch.complex64)
        C = mr.CoilKernels(kernels, n)
        F = mr.FFT(C.oshape, axes=tuple(range(-len(n), 0)))
        M = mr.Diagonal(torch.rand(n), F.oshape)
        for way in ([C, F], [F.H, C.H], [C, F, M, F.H, C.H]):
            assert _checked(0, passes, monkeypatch, factors=way) is None


def test_other_numbers_at_the_same_address(passes, monkeypatch):
    """What a thread keeps of a run is not taken for the next one's."""
    kernels = torch.randn(4, 6, 6, 6, dtype=torch.complex64)
    C = mr.CoilKernels(kernels, (16, 20, 24))
    assert C.kernels.data_ptr() == kernels.data_ptr()
    monkeypatch.setattr(_composed, "_library", lambda d: _composed._entries(passes))
    F = mr.FFT(C.oshape, axes=(1, 2, 3))
    op = _composed.composed(F @ C, torch.device("cpu"))
    x = torch.randn(C.ishape, dtype=torch.complex64)
    first = op._apply_native(x)
    kernels.mul_(2)
    # One row of the old maps would be 1e-2 off, whichever thread has which 1e-7.
    assert float((op._apply_native(x) - 2 * first).norm() / first.norm()) < 1e-6


@pytest.mark.parametrize("threads", [1, 2])
def test_other_numbers_while_some_threads_rest(threads, passes, monkeypatch):
    """A thread without work in this run still holds what it made in the one before,
    which the others looked up: most of the image had the old maps."""
    monkeypatch.setattr(_composed, "_library", lambda d: _composed._entries(passes))
    kernels = torch.randn(4, 6, 6, 6, dtype=torch.complex64)
    C = mr.CoilKernels(kernels, (16, 20, 24))
    F = mr.FFT(C.oshape, axes=(1, 2, 3))
    op = _composed.composed(F @ C, torch.device("cpu"))
    x = torch.randn(C.ishape, dtype=torch.complex64)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        first = op._apply_native(x)
        kernels.mul_(2)
        torch.set_num_threads(threads)
        assert float((op._apply_native(x) - 2 * first).norm() / first.norm()) < 1e-6
    finally:
        torch.set_num_threads(before)


def test_passes_cut_to_a_small_cache():
    """Every test above, with a cache of a core that holds 256 numbers: a thread makes
    the maps for some rows, and for those that fold on each other."""
    here = {**os.environ, "MRLANG_CORE_CACHE": "4"}
    asked = "random or volume or numbers"
    ran = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", __file__, "-k", asked],
        env=here,
        capture_output=True,
        text=True,
    )
    assert ran.returncode == 0, ran.stdout[-3000:]


def test_listed_beside_the_other_ways(planner, monkeypatch):  # noqa: F811
    """A processor has them by its rules.  A card has them beside a transform along an
    outer axis, for whoever asks by name, and what it lacks is said by name."""
    C, *rest, _ = _normal()
    made = mr.CoilKernels(torch.randn(C.oshape[0], 4, 5, 3) + 0j, C.ishape)
    factors = [made, *rest, made.H]
    processor = _plans(planner, monkeypatch, 0, factors)
    assert processor[0].state == ELIGIBLE and processor[0].chosen
    assert planner.asked(processor[0].name.encode()) == b""
    card = _plans(planner, monkeypatch, 1, factors)
    listed = [c for c in card if c.state == ELIGIBLE]
    assert listed and not any(c.chosen for c in card)
    assert planner.asked(listed[0].name.encode()) == b""
    row = mr.CoilKernels(torch.randn(3, 5) + 0j, (16,))  # has no outer axis
    F = mr.FFT(row.oshape, axes=(1,))
    card = _plans(planner, monkeypatch, 1, [row, F, F.H, row.H])
    assert not any(c.state == ELIGIBLE for c in card)
    assert NOT_MADE in {c.why for c in card if c.state == NOT_COMPILED}
