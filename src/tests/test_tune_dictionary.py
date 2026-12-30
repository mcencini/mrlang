"""CPU dictionary selection against independent caps and prescribed timings."""

import mrlang as mr
import pytest
import torch
from mrlang import _tune_dictionary as tune


def inputs():
    rng = torch.Generator().manual_seed(254)
    atoms = torch.randn(1025, 4, generator=rng)
    x = torch.randn(3, 17, 4, dtype=torch.complex64, generator=rng).mT
    values = torch.arange(len(atoms)).view(-1, 1)
    return atoms, x, values


def test_default_and_reuse():
    a, x, v = inputs()
    before = x.clone()
    plan = mr.tune_dictionary(a, x, v, axis=-2, projections=2)
    assert type(plan.dictionary) is mr.Dictionary
    assert [t.method for t in plan.trials] == ["ordinary"]
    assert plan.chosen.retained_bytes > a.nbytes + v.nbytes
    assert torch.equal(before, x)
    assert torch.equal(
        plan.dictionary.match(x, 1).index, mr.Dictionary(a).match(x, 1).index
    )
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_dictionary(a, x, v, axis=1, budget=21000)


def test_tight_budget(monkeypatch):
    a, x, v = inputs()
    cap = len(a) * (8 + 4 + 8)
    original = tune._build
    attempted = []

    def record(name, *args):
        attempted.append(name)
        return original(name, *args)

    monkeypatch.setattr(tune, "_build", record)
    opts = dict(max_label_change=1, axis=1, projections=3, matches=2)
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_dictionary(a, x, v, budget=cap - 1, **opts)
    assert not attempted
    plan = mr.tune_dictionary(a, x, v, budget=cap, **opts)
    assert attempted == ["compact"]
    assert plan.chosen.retained_bytes == cap
    assert plan.chosen.changed_fraction is None
    assert set(plan.rejected) == {"ordinary", "ordered", "regrouped"}
    assert plan.tuning_ns >= plan.chosen.first_ns > 0
    d = plan.dictionary
    ref = tune.CompactDictionary(a, v, native=True)
    for got, want in zip(d.match(x, 1), ref.match(x, 1), strict=True):
        assert torch.equal(got, want)
    assert torch.equal(d.project(x.clone(), 1), ref.project(x.clone(), 1))


def test_ambiguous_labels_and_projection_only():
    rng = torch.Generator().manual_seed(254)
    a = torch.randn(64, 4, generator=rng)
    a[1::2] = a[::2] + 1e-4 * torch.randn(32, 4, generator=rng)
    x = a.T.contiguous()
    ref = mr.Dictionary(a).match(x)
    compact = tune.CompactDictionary(a, native=True).match(x)
    changed = int((ref.index != compact.index).sum()) / len(a)
    assert 0 < changed < 1
    opts = dict(projections=3, matches=0)
    plan = mr.tune_dictionary(a, x, max_label_change=0, **opts)
    assert plan.chosen.method == "ordinary"
    assert "labels" in plan.rejected["compact"]
    cap = 12 * len(a)
    with pytest.raises(ValueError, match="labels"):
        mr.tune_dictionary(a, x, budget=cap, max_label_change=changed / 2, **opts)
    admitted = mr.tune_dictionary(a, x, budget=cap, max_label_change=changed, **opts)
    assert admitted.chosen.changed_fraction == changed
    assert admitted.chosen.method == "compact"


def test_reuse_crossovers(monkeypatch):
    a, x, v = inputs()
    # Increasing setup and decreasing steady cost. No assertion on wall time.
    times = {
        "ordinary": (1, 100),
        "compact": (150, 25),
        "ordered": (500, 10),
        "regrouped": (1000, 1),
    }

    def trial(name, *args):
        return name, None, times[name][0]

    monkeypatch.setattr(tune, "_trial", trial)
    monkeypatch.setattr(tune, "_warm", lambda d, *args: (10, times[d][1], 5))
    monkeypatch.setattr(tune, "retained_bytes", lambda d: 1)
    for count, method in [
        (1, "ordinary"),
        (8, "compact"),
        (40, "ordered"),
        (100, "regrouped"),
    ]:
        plan = mr.tune_dictionary(
            a, x, v, axis=1, projections=count, max_label_change=1
        )
        assert plan.chosen.method == plan.dictionary == method


@pytest.mark.parametrize(
    "opts",
    [
        dict(rounds=0),
        dict(matches=False),
        dict(projections=-1),
        dict(matches=0),
        dict(axis=-4),
        dict(budget=-1),
        dict(max_label_change=float("nan")),
        dict(max_label_change=True),
        dict(max_label_change=1.1),
    ],
)
def test_bad_controls(opts):
    with pytest.raises(ValueError):
        mr.tune_dictionary(torch.eye(4), torch.ones(4, 5), **opts)


def test_parameter_guard_checks_every_column_and_respects_label_limit():
    rng = torch.Generator().manual_seed(254)
    a = torch.randn(64, 4, generator=rng)
    a[1::2] = a[::2] + 1e-4 * torch.randn(32, 4, generator=rng)
    values = torch.stack((torch.ones(64), torch.arange(64)), dim=1)
    x = a.T.repeat(1, 65)
    exact = mr.Dictionary(a, values).match(x)
    approx = tune.CompactDictionary(a, values, native=True).match(x)
    rmse = float(
        (exact.values.double() - approx.values.double()).square().mean(1).sqrt().max()
    )
    assert rmse > 0
    opts = dict(values=values, budget=64 * 20, matches=2)
    accepted = mr.tune_dictionary(a, x, max_value_rmse=rmse, **opts)
    assert accepted.chosen.method == "compact"
    assert accepted.chosen.value_rmse == rmse
    with pytest.raises(ValueError, match="parameter RMSE"):
        mr.tune_dictionary(a, x, max_value_rmse=rmse * 0.9, **opts)
    with pytest.raises(ValueError, match="labels"):
        mr.tune_dictionary(a, x, max_value_rmse=rmse, max_label_change=0, **opts)
    with pytest.raises(ValueError, match="values"):
        mr.tune_dictionary(a, x, max_value_rmse=0.1)
    with pytest.raises(ValueError, match="max_value_rmse"):
        mr.tune_dictionary(a, x, max_value_rmse=float("inf"), **opts)


def test_native_index_budget_and_autograd():
    a, x, v = inputs()
    plan = mr.tune_dictionary(
        a, x, v, axis=1, matches=2, projections=2, max_label_change=1
    )
    sizes = {t.method: t.retained_bytes for t in plan.trials}
    assert sizes["compact"] == 20500
    if "ordered" in sizes:
        assert sizes["ordered"] == 24736
    if "regrouped" in sizes:
        assert sizes["regrouped"] == 28904
    tight = mr.tune_dictionary(
        a, x, v, axis=1, max_label_change=1, budget=sizes["compact"]
    )
    inp = x.detach().requires_grad_()
    out = mr.priors.InDictionary(tight.dictionary, axis=1).prox(inp, 1.0)
    (grad,) = torch.autograd.grad(out, inp, torch.ones_like(x))
    # The VJP uses the atom selected at x, including for a constant cotangent.
    unit = torch.nn.functional.normalize(a.double()).half().float()
    unit = torch.nn.functional.normalize(unit)
    fixed = unit[tight.dictionary.match(x, 1).index.long()].movedim(-1, 1)
    torch.testing.assert_close(grad, (fixed * fixed.sum(1, keepdim=True)).cfloat())


def test_warm_lower_bound(monkeypatch):
    class Fixed:
        def match(self, x, axis):
            pass

    # At two calls the even median could still be (0 + 10) / 2.
    # After three calls it must be 10, regardless of the fourth.
    ticks = iter(range(0, 200, 10))
    monkeypatch.setattr(tune, "perf_counter_ns", lambda: next(ticks))
    assert tune._warm(Fixed(), None, 0, 2, 0, 4, 0) == (0, 0, 0)
    assert tune._warm(Fixed(), None, 0, 2, 0, 4, 6) == (10, 0, 3)
    assert tune._warm(Fixed(), None, 0, 2, 0, 5, 11) == (10, 0, 5)
