"""Independent Fourier and in-loop checks for the CPU dictionary experiment."""

import math
from unittest.mock import patch

import mrlang as mr
import pytest
import torch
from mrlang import _runtime

from bench.quantitative_integration import FISTA, _accept, compare, fixture


def test_original_residual_by_dense_dft():
    n = 8
    maps, mask, basis, _, _, scan, residual = fixture(n, 200)
    _, data = scan(0)
    axis = torch.arange(n, dtype=torch.float64) - n // 2
    dft = torch.exp(-2j * math.pi / n * torch.outer(axis, axis)) / math.sqrt(n)
    v = torch.randn(
        4, n, n, dtype=torch.complex64, generator=torch.Generator().manual_seed(850)
    )
    signals = (basis.cdouble().T @ v.cdouble().flatten(1)).reshape(-1, n, n)
    pred = (dft @ (maps.cdouble()[:, None] * signals) @ dft.T) * mask
    direct = float((pred - data).norm() / data.cdouble().norm())
    assert residual(v, data) == pytest.approx(direct, rel=1e-13)
    assert residual(v * 0, data) == pytest.approx(1.0)


def test_paired_dictionary_feedback(monkeypatch):
    if (
        _runtime.solver_library("cpu") is None
        or _runtime.formula_library("cpu") is None
        or _runtime.cpu_lines() is None
    ):
        pytest.skip("needs CPU solvers, formula and lines")
    actual = mr.fista
    calls = []

    def observe(normal, rhs, prior, **settings):
        d = prior.dictionary
        with patch.object(d, "project", wraps=d.project) as project:
            result = actual(normal, rhs, prior, **settings)
        calls.append(project.call_count)
        return result

    monkeypatch.setattr(mr, "fista", observe)
    out = compare(rounds=2)
    assert calls == [FISTA + 1] * 6
    assert out["calibration_ms"] > 0
    assert out["fp16"]["retained_bytes"] < out["ordinary"]["retained_bytes"]
    for name in ("ordinary", "fp16"):
        result = out[name]
        assert 0 < result["retained_bytes"] <= out["dictionary_budget_bytes"]
        assert [row["scan"] for row in result["records"]] == [1, 2]
        assert result["median_ms"] > 0
    row = out["fp16"]["records"][0]
    with pytest.raises(ArithmeticError):
        _accept(dict(row, original_fit_error=0.1))
