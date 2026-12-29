"""Contract checks for the CPU experiment, separate from the public CG API."""

import pytest
import torch
from bench_auto_cg import measure, proposal, screened
from test_precond import problem


@pytest.mark.parametrize("shift", [0.0, -1.0, 1e-50, 1e40, float("nan"), float("inf")])
def test_unproven_shift_does_not_consult_the_planner(shift):
    assert proposal(None, None, shift, 300)[0] is None


def test_singular_system_can_change_solution_with_same_residual():
    # One preconditioned CG step from zero, A = [1 0], right side A.H(1).
    normal = torch.diag(torch.tensor([1.0, 0.0]))
    b = torch.tensor([1.0, 0.0])
    inverse = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    d = inverse @ b
    x = d * ((b @ d) / (d @ normal @ d))
    assert torch.equal(normal @ x, b)
    assert not torch.equal(x, b)
    assert proposal(normal, b, 0, 300)[0] is None


def test_shifted_radial_probe_checks_original_residual():
    encoding, b, top = problem("radial", "cpu", 64)
    run = measure(encoding, b, top * 1e-3, repeats=1)
    assert run["reached"]
    assert run["samples"]["auto"][0]["spectrum_bytes"] > 0
    assert run["relative_difference"] < 0.005
    short = measure(encoding, b, top * 1e-3, iters=1, repeats=1)
    assert not short["reached"]
    assert short["speedup"] is None


def test_spread_screen_and_shift_guards():
    encoding, b, top = problem("radial", "cpu", 64)
    normal = encoding.N
    assert screened(normal, b, top * 1e-4, 300)[0] is not None
    assert screened(normal, b, top, 300)[0] is None
    assert screened(normal, b, top * 1e-4, 2)[0] is None
    assert screened(normal, b * 0, top, 300)[0] is None
    assert screened(normal, b, 0, 300)[0] is None
