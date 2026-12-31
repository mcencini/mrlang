"""Independent adjoint pairing and smoke coverage of the full CPU comparison."""

import pytest
import torch
from mrlang import _runtime

from bench.noncartesian_integration import _Fourier, _scan, compare


@pytest.mark.parametrize("temporal", [False, True])
def test_reference_pair(temporal):
    image, *inputs = _scan(8, temporal)
    oracle = _Fourier(*inputs)
    x = image.cdouble()
    ax = oracle.forward(x)
    y = torch.randn(
        ax.shape, dtype=ax.dtype, generator=torch.Generator().manual_seed(858)
    )
    torch.testing.assert_close(
        torch.vdot(ax.flatten(), y.flatten()),
        torch.vdot(x.flatten(), oracle.adjoint(y).flatten()),
        atol=1e-11,
        rtol=1e-11,
    )


@pytest.mark.parametrize("temporal", [False, True])
def test_replay(temporal):
    if _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None:
        pytest.skip("needs native CPU passes and CG")
    result = compare(8, temporal, pairs=2)
    assert any(t["toeplitz"] and not t["rejection"] for t in result["trials"])
    for key in ("structural", "tuned"):
        assert len(result[key]) == 2
        for row in result[key]:
            assert row["steps"] > 0 and row["total_ms"] >= row["solve_ms"] > 0
            assert row["toeplitz"] == (key == "tuned" and result["toeplitz"])
