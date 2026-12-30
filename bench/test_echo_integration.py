"""Stationarity, mixed derivative and matched-precision replay checks."""

import pytest
import torch
from mrlang import _runtime

from bench.echo_integration import _case, _check, _products, _reference, compare


def test_reduced_reference():
    p, t, lam, sample = _case(5)
    y = sample(10)
    fitted, first, mixed = _products("reference", p, y, t, lam)
    g, residual = _check(fitted, p, y, t, lam)
    assert g < 1e-11 and residual > 0.01
    assert _check(p, p, y, t, lam)[0] > 0.01

    # Perturb penalty and sample times independently, then refit from the
    # original prior. Keep the observations fixed for all four corners.
    h = 2e-4
    direction = torch.linspace(-1, 1, len(t), dtype=torch.float64)

    def loss(a, b):
        fit = _reference(
            p.cdouble(), y.cdouble(), t.double() + a * direction, lam.double() + b
        )
        return fit[0].real.mean()

    def slope(a):
        return (loss(a, h) - loss(a, -h)) / (2 * h)

    torch.testing.assert_close(first, slope(0), atol=1e-8, rtol=1e-6)
    fd = (slope(h) - slope(-h)) / (2 * h)
    assert fd.abs() > 0.01
    torch.testing.assert_close(mixed @ direction, fd, atol=1e-7, rtol=2e-6)


def test_paired_fit():
    if _runtime.solver_library("cpu") is None:
        pytest.skip("needs native CPU solves")
    report = compare(n=8, rounds=2, mixed_first=True)
    assert report["first_method"] == "mixed"
    assert report["compact_only_rejected"]
    assert report["compact_only_stationarity"] > 1e-5
    for name in ("full", "mixed"):
        result = report[name]
        assert len(result["records"]) == 3 and result["median_ms"] > 0
        assert 0 < result["peak_tensor_bytes"] <= report["budget_bytes"]
        for row in result["records"]:
            assert row["stationarity"] <= 1e-5 and row["residual"] > 0.01
            assert row["mixed_error"] < 5e-4
