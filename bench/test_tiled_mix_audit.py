"""Diagnostic tests for Toeplitz products and row-dependent gain precision."""

import pytest
from mrlang import _runtime

from bench.tiled_mix import compare, toeplitz

pytestmark = pytest.mark.skipif(_runtime.cpu_lines() is None, reason="needs CPU lines")


def test_uneven_tiles():
    case = compare(3)
    r = case["results"]
    assert r["int8:row_block"]["worst_row"] < 0.02
    assert r["int8:global"]["worst_row"] > 0.8
    for name, row in r.items():
        if name != "untiled":
            output = case["sites"] * case["rank"] * 8
            assert row["normal_tensor_peak"] <= row["workspace_bytes"] + output
            assert row["energy_gap"] < 1e-6 and row["adjoint_gap"] < 1e-6


def test_toeplitz_hazards():
    if _runtime.solver_library("cpu") is None:
        pytest.skip("needs CPU solvers")
    rows = toeplitz(20)["results"]
    assert rows["int8:row"]["hermitian"] > 1e-3
    assert rows["int8:block"]["min_eigenvalue"] < -0.001
    for name in ("int8:row", "int8:block"):
        assert rows[name]["0.001"]["route"] == "direct"
        assert rows[name]["0.001"]["image_relative"] == 0
    assert rows["fp32"]["0.001"]["route"] == "transfer"
    assert rows["fp16"]["0.1"]["route"] == "transfer"
    assert rows["bf16"]["0.1"]["route"] == "transfer"
