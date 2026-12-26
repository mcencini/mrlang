"""SENSE on a regular pattern in one step: the solution conjugate gradients
come to, and the patterns it has to refuse."""

import mrlang as mr
import pytest
import torch
from test_lattice import CASES, far, lines

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
WHOLE = ("one axis", "partitions", "both", "shifted")


def problem(shape, mask, device="cpu"):
    torch.manual_seed(0)
    maps = torch.randn(12, *shape, dtype=torch.complex64, device=device)
    x = torch.randn(shape, dtype=torch.complex64, device=device)
    A = mr.Sense(maps, mask=mask.to(device))
    noise = torch.randn(maps.shape, dtype=torch.complex64, device=device)
    return maps, A, A(x) + 0.1 * mask.to(device) * noise


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", WHOLE)
def test_it_is_the_solution_of_regularised_sense(name, device):
    shape, mask = CASES[name]
    maps, A, y = problem(shape, mask, device)
    got = mr.SenseUnfolding(maps, mask, 0.5)(y)
    assert far(got, mr.cg(A.N, A.H(y), lam=0.5, iters=80)) < 2e-6


@pytest.mark.parametrize("name", ["shifted", "both"])
def test_places_solved_a_few_at_a_time_are_the_same(name, monkeypatch):
    shape, mask = CASES[name]
    maps, _, y = problem(shape, mask)
    want = mr.SenseUnfolding(maps, mask, 0.5)(y)
    monkeypatch.setattr("mrlang._unfold._ENTRIES", 1)
    assert far(mr.SenseUnfolding(maps, mask, 0.5)(y), want) < 1e-6


def test_one_slice():
    mask = lines((1, 24), 3, first=(0, 1))[0]
    maps, A, y = problem((24, 10), mask)
    got = mr.SenseUnfolding(maps, mask, 0.5)(y)
    assert far(got, mr.cg(A.N, A.H(y), lam=0.5, iters=80)) < 2e-6


def test_lines_left_out_by_partial_fourier_count_as_zeros():
    shape = (8, 24, 10)
    whole, part = lines(shape, 2, 2, 1), lines(shape, 2, 2, 1, below=(0, 5))
    maps, _, y = problem(shape, part)
    got = mr.SenseUnfolding(maps, part, 0.5)(y)
    assert far(got, mr.SenseUnfolding(maps, whole, 0.5)(part * y)) < 1e-6


def test_other_patterns_are_refused():
    irregular = torch.ones(1, 24, 1)
    irregular[:, [3, 4, 9]] = 0
    for shape, mask in ((8, 24, 10), irregular), CASES["shifted by part of a place"]:
        maps = torch.ones(2, *shape, dtype=torch.complex64)
        with pytest.raises(ValueError, match="mr.cg"):
            mr.SenseUnfolding(maps, mask, 0.5)
