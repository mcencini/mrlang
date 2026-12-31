"""Numerical coefficient envelopes, observed drift and deterministic recovery."""

import json
import math

import mrlang as mr
import pytest
import torch
from mrlang import _runtime
from mrlang._precision_policy import _propagate
from test_jacobian_precision import fixture

pytestmark = pytest.mark.skipif(_runtime.cpu_lines() is None, reason="needs CPU lines")


def test_coil_objective_and_correlated_noise(monkeypatch):
    gen = torch.Generator().manual_seed(254)
    x = torch.randn(8, 8, generator=gen, dtype=torch.complex64)
    diag = torch.rand(8, 8, generator=gen) + 0.4
    maps = torch.randn(3, 8, 8, generator=gen, dtype=x.dtype)
    op = mr.Coils(maps, x.shape) @ mr.Diagonal(diag)
    plan = mr.plan_precision(op, max_error=1)
    reference = maps * (diag * x)
    b = torch.randn(reference.shape, generator=gen, dtype=x.dtype)
    std = torch.rand(3, 1, 1, generator=gen)
    psi = torch.tensor([[2, 1j, 0], [-1j, 1, 0], [0, 0, 3]], dtype=x.dtype)
    noise = mr.uncertainty.Noisy(b, std, coils=psi)

    def forbid(*_):
        raise AssertionError("no draws")

    monkeypatch.setattr(mr.uncertainty.Noisy, "_run", forbid)
    y, report = mr.PrecisionPolicy().check(plan, x, target=noise, reference=reference)
    json.dumps(report, allow_nan=False)
    assert report["fallback"] is None
    d = y.cdouble() - reference
    r = reference.cdouble() - b

    def sigma(t):
        v = (t * std).flatten(1)
        return float((v.conj() * (psi.cdouble() @ v)).real.sum().sqrt())

    measured = report["measured"]
    assert measured["output_l2"] == pytest.approx(float(d.norm()))
    change = float(((y.cdouble() - b).abs().square() - r.abs().square()).sum()) / 2
    assert measured["objective_abs"] == pytest.approx(abs(change))
    assert report["anchor_objective_linearized_std"] == pytest.approx(sigma(r))
    assert measured["objective_drift_std"] == pytest.approx(sigma(d))
    for key in ("output_l2", "objective_abs"):
        assert 0 < measured[key] <= report["coefficient_bounds"][key]
    for policy in [
        mr.PrecisionPolicy(max_output_error=0),
        mr.PrecisionPolicy(max_objective_error=0),
    ]:
        got, rejected = policy.check(plan, x, target=b, reference=reference)
        assert got is reference
        assert "reference" in rejected["fallback"]
        assert rejected["measured"]["objective_abs"] == measured["objective_abs"]
    policy = mr.PrecisionPolicy(measured["output_l2"], measured["objective_abs"])
    accepted, again = policy.check(plan, x, target=b, reference=reference)
    assert torch.equal(accepted, y)
    assert again["fallback"] is None


@pytest.mark.parametrize("kind", ["locker", "echo"])
@pytest.mark.parametrize("action", ["jvp", "vjp", "normal"])
def test_fixed_jacobian(kind, action):
    model, _, point, dx, dy = fixture(kind)
    plan = mr.plan_jacobian(model, point, max_error=0.1)
    baseline = mr.plan_jacobian(model, point)
    x = dy if action == "vjp" else dx
    ref = getattr(baseline, action)(x)
    y, report = mr.PrecisionPolicy().check(plan, x, reference=ref, action=action)
    bound = plan.normal_error_bound if action == "normal" else plan.error_bound
    assert torch.equal(y, getattr(plan, action)(x))
    assert report["plan"]["fixed_linearization"]
    assert report["coefficient_bounds"]["output_l2"] == pytest.approx(
        bound * float(x.cdouble().norm())
    )
    assert report["measured"]["output_l2"] <= report["coefficient_bounds"]["output_l2"]
    json.dumps(report, allow_nan=False)


def test_tiled_int8_and_no_reference():
    gen = torch.Generator().manual_seed(254)
    w = torch.randn(3, 2, 9, generator=gen)
    x = torch.randn(2, 9, generator=gen, dtype=torch.complex64)
    plan = mr.plan_tiled_mix(
        mr.Mix(w, x.shape), storage="int8", scaling="row_block", tile=4, max_error=1
    )
    y, report = mr.PrecisionPolicy().check(
        plan, x, target=torch.zeros(3, 9, dtype=x.dtype)
    )
    assert report["objective_anchor"] == "candidate"
    assert report["measured"] == {}
    assert report["plan"]["scaling"] == "row_block"
    assert report["plan"]["storage"] == "int8"
    assert report["approximate_coefficients"]
    assert torch.equal(y, plan(x))
    json.dumps(report, allow_nan=False)


def test_nonfinite_and_limits():
    x = torch.full((8, 8), 2e38, dtype=torch.complex64)
    plan = mr.plan_precision(mr.Diagonal(torch.full((8, 8), 2.0)))
    p = mr.PrecisionPolicy()
    with pytest.raises(FloatingPointError):
        p.check(plan, x)
    # A finite supplied fallback is trusted, even on an execution failure.
    ref = torch.ones_like(x)
    y, report = p.check(plan, x, reference=ref)
    assert y is ref and "nonfinite" in report["fallback"]
    assert report["measured"] == {}
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="reference"):
        mr.PrecisionPolicy(0).check(plan, x)
    with pytest.raises(ValueError, match="target"):
        mr.PrecisionPolicy(None, 0).check(plan, x, reference=ref)
    with pytest.raises(ValueError, match="reference"):
        p.check(plan, x, reference=x[:1])
    with pytest.raises(ValueError, match="target"):
        p.check(plan, x, target=x * math.inf)
    with pytest.raises(ValueError, match="fixed"):
        p.check(plan, x.clone().requires_grad_())
    with pytest.raises(ValueError, match="forward"):
        p.check(plan, x, action="normal")
    with pytest.raises(TypeError, match="plan"):
        p.check(object(), x)
    for bad in (-1, True, math.inf, math.nan):
        with pytest.raises(ValueError, match="limit"):
            mr.PrecisionPolicy(max_output_error=bad)


def test_underflowing_envelope_is_not_zero():
    tiny = math.nextafter(0, 1)
    assert _propagate(tiny, 0.5, 0) == dict(output_l2=tiny, objective_abs=tiny)
    with pytest.raises(ValueError, match="range"):
        _propagate(1.0e308, 2.0, None)


def test_shared_target_and_loss_cancellation():
    # A huge residual orthogonal to the drift erases the difference
    # when subtracting two FP64 losses. The quadratic term still matters.
    x = torch.zeros((8, 8), dtype=torch.complex64)
    x[0, 0] = 1
    plan = mr.plan_precision(mr.Diagonal(torch.ones(x.shape)))
    ref = torch.zeros_like(x)
    b = torch.full_like(x, 1e30j)
    std = torch.ones(8, 1) * 1e-30
    noise = mr.uncertainty.Noisy(b, std)
    out, report = mr.PrecisionPolicy(max_objective_error=0.1).check(
        plan, x, target=noise, reference=ref
    )
    assert out is ref
    assert report["measured"]["objective_abs"] == 0.5
    assert report["measured"]["objective_drift_std"] == float(std[0, 0])
    assert report["anchor_objective_linearized_std"] == pytest.approx(8.0)
    # A mismatch to an unrelated reference can occur at zero coefficient
    # rounding. The measured gate and analytical envelope are independent.
    assert report["coefficient_bounds"]["objective_abs"] == 0


def test_tuned_program_recovers_full_result():
    g = torch.Generator().manual_seed(971)
    w = torch.rand(6, 3, 601, generator=g)
    x = torch.randn(3, 601, generator=g, dtype=torch.complex64)
    plan = mr.tune_precision(
        mr.Mix(w, x.shape), x, max_error=0.1, max_bytes=18000, tiles=(21,), samples=1
    )
    ref = torch.einsum("mki,ki->mi", w.cdouble(), x.cdouble()).cfloat()
    result, report = mr.PrecisionPolicy(max_output_error=0).check(
        plan, x, reference=ref
    )
    assert torch.equal(result, ref)
    assert report["fallback"]
    assert report["plan"]["selected"] == plan.report["selected"]
    json.dumps(report, allow_nan=False)
