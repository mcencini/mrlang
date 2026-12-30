"""Small independent checks for the Cartesian program comparison."""

import math

import pytest
import torch
from mrlang import _runtime

from bench.cartesian_integration import _phantom, _residual, compare


@pytest.mark.parametrize("regular", [True, False])
def test_original_equation(regular):
    n = 8
    maps, mask, _ = _phantom(n, regular)
    assert int(mask.sum()) == n * n // 2
    pos = torch.arange(n, dtype=torch.float64) - n // 2
    dft = torch.exp(-2j * math.pi / n * torch.outer(pos, pos)) / math.sqrt(n)
    matrix = torch.kron(dft, dft) * maps.cdouble().reshape(6, 1, -1)
    matrix = (matrix * mask.reshape(1, -1, 1)).reshape(-1, n * n)
    b = torch.randn(
        maps.shape, dtype=maps.dtype, generator=torch.Generator().manual_seed(7)
    )
    damp = 0.1
    h = matrix.mH @ matrix + damp**2 * torch.eye(n * n, dtype=torch.complex128)
    x = torch.linalg.solve(h, matrix.mH @ b.cdouble().flatten()).reshape(n, n)
    assert _residual(maps, mask, b, damp, x) < 1e-12
    assert _residual(maps, mask, b, damp, x * 0) == pytest.approx(1.0)


@pytest.mark.parametrize("regular", [True, False])
def test_comparison(regular):
    if _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None:
        pytest.skip("needs native CPU passes and CG")
    out = compare(16, regular, rounds=2)
    assert out["calibration_ms"] > 0
    assert out["cold_structural_ms"] > 0
    for name in ("structural", "tuned"):
        report = out[name]
        assert report["worst_residual"] <= out["accuracy"]
        assert 0 < report["peak_bytes"] <= out["budget_bytes"]
        assert len(report["records"]) == 2 and report["median_ms"] > 0
    if out["selected"] == "auto":
        assert out["break_even"] is None
