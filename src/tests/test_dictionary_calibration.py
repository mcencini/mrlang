"""Public CPU calibration when only the rounded dictionary can fit."""

import mrlang as mr
import pytest
import torch
from mrlang import _tune_dictionary as tune
from test_dictionary import decays, image


@pytest.mark.parametrize("k", [1, 5, 32, 64])
@pytest.mark.parametrize(
    "signals,atoms",
    [
        (torch.float32, torch.float32),
        (torch.complex64, torch.float32),
        (torch.complex64, torch.complex64),
    ],
)
def test_original_labels(k, signals, atoms):
    rows = decays(1033, k, atoms)
    rows[512] = rows[0]
    rows[1028] = rows[511]
    rows[1027] = rows[512] * 1.0000001
    x = image(rows, (17, 61), signals, noise=0.005)[0]
    x[:, 0, 0] = 0
    x[:, 0, 1] = rows[512]
    x[:, 0, 2] = rows[1028]
    x = x.movedim(0, 1).conj()
    rows = rows.conj()
    reference = mr.Dictionary(rows).match(x, -2)
    result = tune._reference_labels(rows, x, -2)
    assert result.dtype == torch.int32
    assert result[0, 0] == 0
    assert torch.equal(result, reference.index)


def test_close_scores_and_cross_tile_ties():
    g = torch.Generator().manual_seed(952)
    a = torch.randn(513, 7, generator=g, dtype=torch.complex64)
    delta = torch.randn(a.shape, generator=g, dtype=a.dtype) * 1e-5
    delta[0] = 0
    rows = torch.cat((a, a + delta), dim=0)
    x = rows.T.contiguous()
    ref = mr.Dictionary(rows).match(x)
    assert ref.index[513] == 0
    assert (ref.index >= 513).any()
    assert torch.equal(tune._reference_labels(rows, x, 0), ref.index)


@pytest.mark.parametrize("matches,projections", [(1, 0), (0, 2), (2, 2)])
def test_budgeted_reference(monkeypatch, matches, projections):
    rows = decays(2049, 16, torch.complex64)
    # Pairs close enough for FP16 rounding to affect a choice.
    rows[1::2] = rows[:-1:2] + 1e-5 * rows[1::2]
    values = torch.stack(
        (torch.arange(len(rows)), torch.arange(len(rows)) % 11), 1
    ).float()
    values[:, 0] *= 2
    x = image(rows, (19, 55), rows.dtype, noise=0.005)[0].movedim(0, 1)
    original = x.clone()
    before = rows.clone()
    ref = mr.Dictionary(rows, values).match(x, 1)
    compact = tune.CompactDictionary(rows, values, native=True).match(x, 1)
    changed = int((ref.index != compact.index).sum()) / ref.index.numel()
    rmse = float(
        (ref.values.double() - compact.values.double())
        .flatten(1)
        .square()
        .mean(1)
        .sqrt()
        .max()
    )
    cap = rows.nbytes // 2 + 4 * len(rows) + values.nbytes
    assert 0 < changed < 1 and rmse > 0

    def forbidden(*args):
        pytest.fail("over-budget ordinary allocation")

    monkeypatch.setattr(mr.Dictionary, "__init__", forbidden)
    opts = dict(
        values=values, axis=1, budget=cap, matches=matches, projections=projections
    )
    plan = mr.tune_dictionary(
        rows, x, **opts, max_label_change=changed, max_value_rmse=rmse
    )
    assert [t.method for t in plan.trials] == ["compact"]
    assert plan.chosen.retained_bytes == cap
    assert plan.chosen.changed_fraction == changed
    assert plan.chosen.value_rmse == rmse
    assert "tiled" in plan.rejected["ordinary"]
    assert torch.equal(rows, before) and torch.equal(x, original)
    with pytest.raises(ValueError, match="changed "):
        mr.tune_dictionary(rows, x, **opts, max_label_change=changed / 2)
    with pytest.raises(ValueError, match="parameter RMSE"):
        mr.tune_dictionary(rows, x, **opts, max_value_rmse=rmse / 2)


def test_fallbacks_and_zero_row():
    g = torch.Generator().manual_seed(952)
    a = torch.randn(514, 4, generator=g)
    x = torch.randn(4, 27, generator=g)
    for r, s in ((a[:8], x), (a[:, ::2], x[::2]), (a, x * 1e21), (a * 1e-24, x)):
        assert tune._reference_labels(r, s, 0) is None
        plan = mr.tune_dictionary(
            r, s, budget=r.nbytes // 2 + 4 * len(r), max_label_change=0.8
        )
        assert plan.trials[0].method == "ordinary"
    a[-1].zero_()
    with pytest.raises(ValueError, match="atom 513 is zero"):
        mr.tune_dictionary(
            a, x, budget=a.nbytes // 2 + 4 * len(a), max_label_change=0.1
        )


def test_ordinary_overflow_cannot_be_bypassed():
    a = torch.ones(64, 4) * 1e-24
    x = torch.ones(4, 1) * 1e24
    with pytest.raises(ArithmeticError, match="nonfinite fit"):
        mr.tune_dictionary(
            a, x, budget=a.nbytes // 2 + 4 * len(a), max_label_change=0.1
        )


def test_skip_impossible_comparisons_and_check_tail(monkeypatch):
    def forbidden(*args):
        pytest.fail("no candidate can fit")

    rows = decays(2050, 32, torch.complex64)
    x = rows[:2].T
    monkeypatch.setattr(tune, "_reference_labels", forbidden)
    monkeypatch.setattr(tune, "_trial", forbidden)
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_dictionary(rows, x, budget=1, max_label_change=0)
    rows[-1, -1] = complex(0, float("inf"))
    with pytest.raises(ValueError, match="finite inputs"):
        mr.tune_dictionary(rows, x, budget=1, max_label_change=0)


def test_old_native_module_and_long_echoes(monkeypatch):
    rows = decays(65, 65)
    assert tune._reference_labels(rows, rows.T, 0) is None
    monkeypatch.setattr(tune, "formula_library", lambda kind: object())
    rows = decays(128, 32)
    assert tune._reference_labels(rows, rows.T, 0) is None


def test_source_and_parameter_alias_counted_once():
    rows = decays(64, 4)
    x = rows[:2].T
    # Reach the preflight exactly. Actual warm tables still cost extra.
    lower = 3 * rows.nbytes + 8 * len(rows)
    plan = mr.tune_dictionary(rows, x, rows, budget=lower, max_label_change=0.1)
    assert plan.trials[0].method == "ordinary"
    separate = mr.tune_dictionary(
        rows, x, rows.clone(), budget=lower, max_label_change=0.1
    )
    assert separate.trials[0].method == "compact"
    assert "tiled" in separate.rejected["ordinary"]
