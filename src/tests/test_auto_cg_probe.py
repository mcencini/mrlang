"""Contract checks for the CPU experiment, separate from the public CG API."""

import pytest
import torch
from bench_auto_cg import measure, proposal, screened
from bench_cg_scale import compare, scaled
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


@pytest.mark.parametrize("top", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_scale_cannot_authorize_setup(top):
    assert scaled(None, None, 1e-4, 300, top=top)[1] == "invalid supplied scale"


def test_supplied_scale_can_skip_without_applying_the_normal(monkeypatch):
    def forbidden(*args):
        pytest.fail("screening used an operator or built a preconditioner")

    monkeypatch.setattr("bench_cg_scale.proposal", forbidden)
    assert scaled(forbidden, None, 0.02, 300, top=2)[0] is None


def test_scale_preserves_shift_and_iteration_guards():
    encoding, b, top = problem("radial", "cpu", 64)
    normal = encoding.N
    assert scaled(normal, b, top * 1e-3, 300, top=top)[0] is not None
    assert scaled(normal, b, 0, 300, top=top)[0] is None
    assert scaled(normal, b, top * 1e-3, 2, top=top)[0] is None


def test_shared_control_suppresses_ratios_if_residual_misses():
    encoding, b, top = problem("radial", "cpu", 64)
    result = compare(encoding, b, top * 1e-3, top, iters=1)
    assert not result["reached"]
    assert result["speedup"] == {"screened": None, "scaled": None}
    assert len({tuple(run) for run in result["rounds"]}) == 6
