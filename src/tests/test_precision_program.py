import json

import mrlang as mr
import pytest
import torch


def problem():
    g = torch.Generator().manual_seed(968)
    w = torch.rand(6, 3, 601, generator=g)
    x = torch.randn(3, 601, generator=g, dtype=torch.complex64)
    return w, x, mr.Mix(w, x.shape)


def test_controlled_ir_and_forecast():
    w, x, op = problem()
    p = mr.tune_precision(
        op, x, max_error=0.1, expected_uses=37, tiles=(39, 101), samples=3
    )
    report = p.report
    json.dumps(report, allow_nan=False)
    rows = report["candidates"]
    assert len(rows) == 10
    assert all("refusal" not in r for r in rows)
    for r in rows:
        (d,) = r["operands"]
        assert d["arithmetic"] == d["accumulator"] == "fp32"
        assert d["coefficient_bytes"] + d["scale_bytes"] <= r["retained_bytes"]
        if d["scaling"] == "row_block":
            assert d["scale_bytes"] == 24 * ((601 + r["tile"] - 1) // r["tile"])
        assert r["forecast_ns"] == r["setup_ns"] + 37 * sorted(r["samples_ns"])[1]
    best = rows[report["selected"]]
    assert best["forecast_ns"] == min(r["forecast_ns"] for r in rows)
    assert (p.retained_bytes, p.workspace_bytes, p.error_bound) == (
        best["retained_bytes"],
        best["workspace_bytes"],
        best["error_bound"],
    )
    error = (
        p(x).cdouble() - torch.einsum("mki,ki->mi", w.cdouble(), x.cdouble())
    ).norm()
    assert error <= (p.error_bound + 1e-6) * x.norm()


def test_only_int8_fits():
    w, x, op = problem()
    p = mr.tune_precision(op, x, max_error=0.1, max_bytes=18000, tiles=(21,), samples=1)
    assert p.retained_bytes + p.workspace_bytes <= 18000
    assert p.operator.storage == "int8"
    assert any("refusal" in r for r in p.report["candidates"])
    with pytest.raises(ValueError, match="no legal"):
        mr.tune_precision(op, x, max_bytes=18000, tiles=(21,))


def test_pinned_and_shared():
    w, x, _ = problem()
    diag = mr.Diagonal(x.clone(), storage=torch.complex64)
    a = mr.Mix(w, x.shape) @ diag
    p = mr.tune_precision(a.N, x, max_error=0.2, samples=2)
    for row in p.report["candidates"]:
        assert len(row["operands"]) == 2
        for d in row["operands"]:
            assert len(d["factors"]) == 2
            if d["logical"] == "complex64":
                assert d["storage"] == "fp32" and d["layout"] == "interleaved pair"
    y = p(x)
    w.zero_()
    assert torch.equal(y, p(x))


@pytest.mark.parametrize(
    "bad",
    [
        dict(tiles=(0,)),
        dict(trials=0),
        dict(max_error=float("nan")),
        dict(samples=True),
        dict(max_bytes=-1),
    ],
)
def test_bad_policy(bad):
    _, x, a = problem()
    with pytest.raises(ValueError):
        mr.tune_precision(a, x, **bad)
