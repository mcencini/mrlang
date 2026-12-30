"""When two coil contributions cancel only after rounding (#254 M3)."""

import mrlang as mr
import pytest
import torch
from mrlang import _runtime

pytestmark = pytest.mark.skipif(
    _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None,
    reason="needs generated CPU passes and CG",
)


@pytest.mark.parametrize("scale", [2.0**-105, 1.0, 2.0**105])
@pytest.mark.parametrize("precond", [None, "jacobi"])
def test_compact_correction_preserves_original_canceling_rhs(scale, precond):
    # The two original sensitivities differ by 2^-15, but both round to
    # one in BF16. Opposite DC measurements would give exactly zero if
    # the solver used the compact operator for the original right side.
    delta = 2.0**-15
    maps = torch.ones(2, 4, 4, dtype=torch.complex64)
    maps[0] += delta
    assert torch.equal(maps.real.bfloat16()[0], maps.real.bfloat16()[1])
    y = torch.zeros_like(maps)
    y[0, 2, 2] = scale * (1 + 0.5j)
    y[1] = -y[0]
    problem = mr.LeastSquares(mr.Sense(maps), y, damp=0.5)
    result = mr.adaptive_cg(
        problem, accuracy=1e-6, map_policy="compact", precond=precond
    )
    assert result.corrections[0].map_storage == torch.bfloat16
    assert result.corrections[-1].outcome == "verified"

    # A centered unitary 4x4 inverse DFT of DC is the constant y_dc / 4.
    # No FFT, operator or solver from the implementation enters this check.
    rhs = delta * y[0, 2, 2].cdouble() / 4
    power = (1 + delta) ** 2 + 1 + problem.damp**2
    exact = rhs / power
    relative = float((result.x - exact).abs().max() / exact.abs())
    assert relative <= 1e-6
    assert result.relative_residual == pytest.approx(relative, abs=1e-10)
    assert relative <= result.image_bound + 1e-10


def test_implicit_response_does_not_round_away_a_data_direction():
    delta = 2.0**-15
    maps = torch.ones(2, 4, 4, dtype=torch.complex64)
    maps[0] += delta
    encoding = mr.Sense(maps)
    data = torch.zeros_like(maps)
    data[:, 2, 2] = 4
    tangent = data.clone()
    tangent[1].neg_()
    # The primal has strong signal. Only the response has cancellation.
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        problem = mr.LeastSquares(encoding, ad.make_dual(data, tangent), damp=0.5)
        fit = mr.adaptive_cg(
            problem, accuracy=1e-6, map_policy="compact", implicit=True
        )
        assert fit.corrections[0].map_storage == torch.bfloat16
        dx = ad.unpack_dual(fit.x).tangent
    expected = delta / ((1 + delta) ** 2 + 1 + 0.5**2)
    torch.testing.assert_close(dx, torch.full_like(dx, expected), rtol=1e-6, atol=0)
