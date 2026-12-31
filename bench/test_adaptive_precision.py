"""Small smoke check. No assertion depends on which timing wins."""

import pytest
from mrlang import _runtime

from bench.adaptive_precision import compare


def test_replay_report():
    if _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None:
        pytest.skip("needs native CPU passes and CG")
    result = compare(8, rounds=4)
    assert result["storage"]["compact"] == "torch.bfloat16"
    assert result["max_relative_residual"] <= result["accuracy"]
    assert result["calibration_ms"] > 0
    assert result["paired_replay_ratio"] > 0
    assert result["break_even_solves"] is None or result["break_even_solves"] > 0
