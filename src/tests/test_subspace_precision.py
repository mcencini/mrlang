"""One CPU program, different precision and layout budgets."""

import json

import mrlang as mr
import pytest
import torch
from mrlang import _runtime

pytestmark = pytest.mark.skipif(_runtime.cpu_lines() is None, reason="needs CPU lines")
caps = getattr(torch.cpu, "get_capabilities", lambda: {})()
integer = hasattr(torch, "_int_mm") and (
    caps.get("avx512_vnni") or caps.get("amx_int8")
)
half = caps.get("avx512_bf16") or caps.get("amx_bf16")


def fixture():
    g = torch.Generator().manual_seed(254)
    w = torch.randn(32, 64, generator=g) / 8
    w[0].zero_()
    x = torch.randn(64, 3, 7, generator=g, dtype=torch.complex64)
    x.view(64, -1)[:, :2].zero_()
    return w, x


def test_generated_default_and_folded_pipeline():
    w, x = fixture()
    op = mr.Mix(w, x.shape)
    pair = mr.Mix(w.T, op.oshape) @ op
    expected = w.T.cdouble() @ (w.cdouble() @ x.cdouble().flatten(1))
    exact = mr.tune_subspace(pair, x, samples=1)
    assert len(exact.report["candidates"]) == 1
    assert exact.report["candidates"][0]["layout"] == "generated"
    torch.testing.assert_close(
        exact(x).flatten(1).cdouble(), expected, atol=5e-6, rtol=3e-6
    )
    p = mr.PrecisionPolicy(max_output_error=0.1, max_objective_error=0.2)
    plan = mr.tune_subspace(
        pair, x, policy=p, target=x, expected_uses=9, tiles=(3,), samples=2
    )
    state = plan.report
    json.dumps(state, allow_nan=False)
    rows = state["candidates"]
    selected = rows[state["selected"]]
    assert any(r["folded"] and "measured" in r for r in rows)
    assert selected["forecast_ns"] == min(
        r["forecast_ns"] for r in rows if "refusal" not in r
    )
    assert selected["measured"]["objective_abs"] <= 0.2
    y, report = p.check(plan, x, target=x, reference=exact(x))
    assert report["fallback"] is None
    w.zero_()
    assert torch.equal(y, plan(x))
    json.dumps(report, allow_nan=False)


@pytest.mark.skipif(not integer, reason="needs INT8 CPU dot")
def test_int8_tile_reduction_and_refusal():
    w, x = fixture()
    op = mr.Mix(w, x.shape)
    budget = w.numel() + 4 * len(w) + 2 * 2 * max(64 * 5, 64 + 4 * 32)
    opts = dict(max_bytes=budget, tiles=(2,), samples=1)
    plan = mr.tune_subspace(op, x, policy=mr.PrecisionPolicy(2), **opts)
    row = plan.report["candidates"][plan.report["selected"]]
    assert row["accumulator"] == "int32" and row["tile"] == 2
    assert plan.retained_bytes + plan.workspace_bytes == budget
    got = plan(x)
    torch.testing.assert_close(got[0], torch.zeros_like(got[0]))
    # Independent integer sum of both channels, with a final incomplete tile.
    scale = (w.double().abs().amax(1, keepdim=True) / 127).float()
    scale[0] = 1
    q = (w.double() / scale).round().long()
    blocks = []
    for part in torch.view_as_real(x).flatten(1).split(4, dim=1):
        gain = float(part.abs().max()) / 127 or 1
        exact = (q[:, :, None] * (part / gain).round().long()).sum(1)
        blocks.append(exact.float() * scale * gain)
    assert torch.equal(torch.cat(blocks, 1), torch.view_as_real(got).flatten(1))
    baseline = mr.plan_precision(op).operator(x)
    y, check = mr.PrecisionPolicy(0).check(plan, x, reference=baseline)
    assert y is baseline and "output_l2" in check["fallback"]
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_subspace(op, x, policy=mr.PrecisionPolicy(1e-8), **opts)
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_subspace(
            op, x, policy=mr.PrecisionPolicy(2), **(opts | {"max_bytes": budget - 1})
        )


@pytest.mark.skipif(not half, reason="needs BF16 CPU dot")
def test_bf16_packing_and_rounding(monkeypatch):
    w, x = fixture()
    op = mr.Mix(w, x.shape)
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"avx512_bf16": True})
    budget = w.numel() * 2 + (32 + 64) * 4 * 2
    plan = mr.tune_subspace(
        op, x, policy=mr.PrecisionPolicy(2), tiles=(2,), samples=1, max_bytes=budget
    )
    row = plan.report["candidates"][plan.report["selected"]]
    assert row["arithmetic"] == "bf16" and row["accumulator"] == "fp32"
    assert row["matmul_output"] == "bf16"
    value = w.bfloat16().double() @ torch.view_as_real(x).flatten(1).bfloat16().double()
    expected = value.bfloat16().float()
    torch.testing.assert_close(
        torch.view_as_real(plan(x)).flatten(1), expected, atol=1.0e-5, rtol=0.008
    )
    with pytest.raises(FloatingPointError):
        plan(torch.full_like(x, torch.finfo(torch.float32).max))


def test_guards():
    w, x = fixture()
    op = mr.Mix(w, x.shape)
    with pytest.raises(ValueError, match="fixed"):
        mr.tune_subspace(op, x.clone().requires_grad_())
    with pytest.raises(ValueError, match="fixed"):
        mr.tune_subspace(mr.Mix(w.clone().requires_grad_(), x.shape), x)
    with pytest.raises(ValueError, match="output"):
        mr.tune_subspace(op, x, policy=mr.PrecisionPolicy())
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_subspace(op, x, max_bytes=1, samples=1)
    with pytest.raises(ValueError, match="real"):
        mr.tune_subspace(mr.Mix(w.cfloat(), x.shape), x)
    with pytest.raises(ValueError, match="positive"):
        mr.tune_subspace(op, x, tiles=(False,))
    plan = mr.tune_subspace(op, x, samples=1)
    with pytest.raises(ValueError, match="fixed"):
        plan(x.clone().requires_grad_())
    with torch.autograd.forward_ad.dual_level():
        with pytest.raises(ValueError, match="fixed"):
            plan(torch.autograd.forward_ad.make_dual(x, x.clone()))
    with pytest.raises(ValueError, match="autocast"), torch.autocast("cpu"):
        plan(x)
    with pytest.raises(FloatingPointError):
        plan(x * torch.nan)


def test_unverified_arithmetic_cannot_displace_full_precision(monkeypatch):
    w, x = fixture()
    op = mr.Mix(w, x.shape)
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {}, raising=False)
    plan = mr.tune_subspace(op, x, policy=mr.PrecisionPolicy(1), samples=1)
    rows = plan.report["candidates"]
    assert rows[plan.report["selected"]]["arithmetic"] == "fp32"
    assert all("unverified" in r["refusal"] for r in rows if r["arithmetic"] != "fp32")


@pytest.mark.skipif(not integer, reason="needs INT8 CPU dot")
def test_int8_extremes_and_reduction_limit():
    # Opposite signed peaks in the same tile test saturating short reductions.
    w = torch.ones(32, 64)
    w[1::2].neg_()
    x = torch.full((64, 2), 1 - 1j)
    plan = mr.tune_subspace(
        mr.Mix(w, x.shape),
        x,
        policy=mr.PrecisionPolicy(0.001),
        samples=1,
        tiles=(1,),
        max_bytes=3000,
    )
    assert plan.report["candidates"][plan.report["selected"]]["accumulator"] == "int32"
    torch.testing.assert_close(plan(x), 64 * x[:32] * w[:, :2])
    w = torch.ones(2, 1041)
    x = torch.ones(1041, 3, dtype=torch.complex64)
    plan = mr.tune_subspace(
        mr.Mix(w, x.shape), x, policy=mr.PrecisionPolicy(1), samples=1
    )
    assert any(
        "exact FP32 conversion" in row.get("refusal", "")
        for row in plan.report["candidates"]
    )
