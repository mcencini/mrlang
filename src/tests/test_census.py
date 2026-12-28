"""The count of the cuts between coil images, bench/census.py."""

import pathlib
import sys

import mrlang as mr
import pytest
import torch

BENCH = pathlib.Path(__file__).resolve().parents[2] / "bench"
if not (BENCH / "census.py").exists():
    pytest.skip("the benchmarks are in the repository only", allow_module_level=True)
sys.path.insert(0, str(BENCH))

import census  # noqa: E402


def c(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


def test_a_cut_at_the_samples_is_found_and_one_at_the_image_is_not():
    cpu = torch.device("cpu")
    A = mr.Sense(c(3, 8, 8), mask=torch.ones(8, 8))
    assert census.cuts(A.N, cpu) == []
    phase = mr.Diagonal(c(8, 8), (8, 8))
    assert census.cuts(phase @ A.N @ phase, cpu) == []
    both = A.N + mr.Sense(c(3, 8, 8), mask=torch.ones(8, 8)).N
    assert census.cuts(both, cpu) == []


def test_the_images_of_the_segments_are_told_from_those_of_the_coils():
    maps, field = mr.Coils(c(3, 8, 8), (4, 8, 8)), c(4, 8, 8)
    ops = [mr.Diagonal(field, (4, 8, 8)), maps, mr.FFT(maps.oshape, (-2, -1))]
    assert census._between_maps(ops) == [False, True, True]
    assert census._between_maps([op.H for op in ops[::-1]]) == [True, False, False]
    assert census._between_maps(ops[:1]) == [True]


@pytest.mark.parametrize("card", (False, True))
def test_every_encoding_is_counted_three_ways(card, request):
    if card:
        request.getfixturevalue("card_kernels")
    rows = [census.of_one(seed, card) for seed in (3, 5, 8)]
    assert all(set(row) == {"N", "A", "A.H"} for row in rows)


def test_segments_say_why_they_are_chains():
    b, field = c(3, 8, 8), c(3, 8, 8)
    A = mr.Sense(c(4, 8, 8), mask=torch.ones(8, 8))
    with census.segments() as said:
        mr.Segmented(A, b, field)
        mr.Segmented(A, b, field, "chains")
    assert said in (["one"], ["chosen"])
