"""Public CPU dictionary with an FP16 screen and borrowed-row refinement."""

import mrlang as mr
import pytest
import torch
from mrlang._compact_dictionary import CompactDictionary


@pytest.mark.parametrize(
    "adtype,xdtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_original_rows_and_bounded_tiles(adtype, xdtype, monkeypatch):
    g = torch.Generator().manual_seed(254)
    base = torch.randn(1031, 16, dtype=adtype, generator=g)
    atoms = base[1:, ::2].conj()
    values = torch.arange(2 * len(atoms)).view(-1, 2)
    d = mr.RefinedDictionary(atoms, values)
    assert d._atoms.data_ptr() == atoms.data_ptr()
    assert d._codes.nbytes == atoms.nbytes // 2
    assert {k for k, v in vars(d).items() if isinstance(v, torch.Tensor)} == {
        "_atoms",
        "_codes",
        "_over",
        "values",
    }
    original = d._original
    counts = []

    def bounded(rows):
        counts.append(len(rows))
        return original(rows)

    monkeypatch.setattr(d, "_original", bounded)
    x = torch.randn(7, 37, 8, generator=g, dtype=xdtype)
    x[2, 1] = 0
    x = x.movedim(2, 1).conj()
    # Independent exhaustive, double precision oracle.
    a = atoms.cdouble()
    query = x.movedim(1, -1).cdouble()
    size = a.norm(dim=1)
    ids = ((query @ a.mH).abs() / size).argmax(-1)
    scale = (query * a[ids].conj()).sum(-1) / size[ids].square()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        fit = d.match(x, axis=-2)
    assert torch.equal(fit.index, ids)
    assert torch.equal(fit.values, values[ids].movedim(-1, 0))
    torch.testing.assert_close(fit.scale.cdouble(), scale, atol=1e-6, rtol=2e-6)
    assert d.project(x, axis=1) is x
    torch.testing.assert_close(
        x.cdouble(), (a[ids] * scale[..., None]).movedim(-1, 1), atol=1e-6, rtol=2e-6
    )
    assert max(counts) <= d._rows
    assert d._batch() * d._tile() <= d._scores


def test_crowded_ties_cross_tiles_and_resolve_rounded_collision():
    # More candidates than one gather block survive every half-precision tie.
    atoms = torch.tensor([[1.0, 1.0]]).repeat(1025, 1)
    atoms[513, 1] += 1e-4
    atoms[-1] = -atoms[513] * 2
    x = (atoms[513] * 2j).repeat(73, 1)
    x[-1] = 0
    compact = CompactDictionary(atoms)
    assert torch.equal(compact._codes[0], compact._codes[513])
    assert compact.match(x, 1).index[0] == 0
    d = mr.RefinedDictionary(atoms)
    fit = d.match(x, 1)
    assert fit.index.tolist() == [513] * 72 + [0]
    torch.testing.assert_close(fit.scale[:-1], torch.full((72,), 2j))
    assert fit.scale[-1] == 0
    assert d.match(x[0]).index.ndim == 0
    assert d.match(x[:0], 1).index.shape == (0,)


def test_refined_saved_labels_and_borrowed_lifetime(monkeypatch):
    g = torch.Generator().manual_seed(259)
    atoms = torch.randn(97, 8, generator=g, dtype=torch.complex64)
    x = torch.randn(66, 8, generator=g, dtype=torch.complex64, requires_grad=True)
    v = torch.randn(66, 8, generator=g, dtype=x.dtype)
    d = mr.RefinedDictionary(atoms)
    prior = mr.priors.InDictionary(d, axis=-1)
    rows = atoms[d.match(x, -1).index.long()]
    expected = rows * ((rows.conj() * v).sum(1) / rows.norm(dim=1).square())[:, None]
    with torch.autograd.forward_ad.dual_level():
        z = torch.autograd.forward_ad.make_dual(x, v)
        tangent = torch.autograd.forward_ad.unpack_dual(prior.prox(z, 1)).tangent
        torch.testing.assert_close(tangent, expected)
    y = prior.prox(x, 1)
    monkeypatch.setattr(d, "_best", lambda *_: pytest.fail("unexpected new search"))
    (grad,) = torch.autograd.grad(y, x, v, retain_graph=True)
    torch.testing.assert_close(grad, expected)
    atoms[1].neg_()
    with pytest.raises(RuntimeError, match="borrowed"):
        torch.autograd.grad(y, x, v)
    with pytest.raises(RuntimeError, match="borrowed"):
        d.match(x, -1)


def test_source_and_projection_guards(monkeypatch):
    with torch.inference_mode():
        with pytest.raises(ValueError, match="versioned"):
            mr.RefinedDictionary(torch.ones(8, 2))
    with pytest.raises(ValueError, match="fixed"):
        mr.RefinedDictionary(torch.ones(8, 2, requires_grad=True))
    atoms = torch.tensor([[1, 0], [1, 1]], dtype=torch.float32)
    d = mr.RefinedDictionary(atoms)
    with pytest.raises(ValueError, match="overwrite"):
        d.project(atoms.mT)
    x = torch.ones(1200, 2)
    x[-1, -1] = float("inf")
    before = x.clone()
    with pytest.raises(ValueError, match="finite"):
        d.project(x, 1)
    assert torch.equal(x, before)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "medium")
    assert d.match(torch.tensor([0.3, 0.9])).index == 1


def test_scale_overflow_and_wide_cancellation():
    x = torch.full((4,), 2e38, dtype=torch.float32)
    d = mr.RefinedDictionary(x[None])
    torch.testing.assert_close(d.match(x).scale, torch.tensor(1.0))
    torch.testing.assert_close(d.project(x.clone()), x)
    with pytest.raises(ArithmeticError, match="unrepresentable"):
        mr.RefinedDictionary(torch.full((1, 4), 1e-20)).match(x)


def _calibration(dtype):
    # A nonzero source offset and unused backing rows count against the cap.
    atoms = torch.ones(80, 2, dtype=dtype)[1:65]
    atoms[1, 1] += 1e-4
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=dtype)
    values = torch.arange(64).float()[:, None]
    cap = (
        atoms.untyped_storage().nbytes()
        + atoms.nbytes // 2
        + 4 * len(atoms)
        + values.nbytes
    )
    return atoms, x, values, cap


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("matches,projections", [(1, 0), (0, 1), (2, 2)])
def test_refined_tuning_exact_cap_and_replay(dtype, matches, projections, monkeypatch):
    from mrlang import _tune_dictionary as tune

    a, x, values, cap = _calibration(dtype)
    before = x.clone()
    opts = dict(
        axis=-1,
        matches=matches,
        projections=projections,
        max_label_change=0,
        max_value_rmse=0,
    )
    # No automatic borrowing merely from supplying an accuracy allowance.
    with pytest.raises(ValueError, match="no eligible"):
        mr.tune_dictionary(a, x, values, budget=cap, **opts)
    attempted = []
    build = tune._build

    def track(name, *args):
        attempted.append(name)
        return build(name, *args)

    monkeypatch.setattr(tune, "_build", track)
    with pytest.raises(ValueError, match=f"needs at least {cap}"):
        mr.tune_dictionary(a, x, values, budget=cap - 1, try_refined=True, **opts)
    assert "refined" not in attempted
    plan = mr.tune_dictionary(a, x, values, budget=cap, try_refined=True, **opts)
    assert isinstance(plan.dictionary, mr.RefinedDictionary)
    assert "tiled" in plan.rejected["ordinary"]
    assert "parameter RMSE" in plan.rejected["compact"]
    assert plan.chosen.method == "refined" and plan.chosen.retained_bytes == cap
    assert plan.chosen.changed_fraction == 0 and plan.chosen.value_rmse == 0
    assert torch.equal(before, x)
    fit = plan.dictionary.match(x, -1)
    assert fit.index.tolist() == [0, 1, 0]
    assert fit.values.tolist() == [[0, 1, 0]]
    ref = mr.Dictionary(a, values)
    torch.testing.assert_close(
        plan.dictionary.project(x.clone(), -1), ref.project(x.clone(), -1)
    )
    a[0].mul_(2)
    with pytest.raises(RuntimeError, match="borrowed"):
        plan.dictionary.match(x, -1)


def test_refined_tuning_guards(monkeypatch):
    from mrlang import _tune_dictionary as tune

    a, x, values, cap = _calibration(torch.float32)
    opts = dict(axis=1, try_refined=True, budget=cap)
    with pytest.raises(TypeError, match="try_refined"):
        mr.tune_dictionary(a, x, axis=1, try_refined=1)
    with pytest.raises(ValueError, match="max_label_change"):
        mr.tune_dictionary(a, x, **opts)
    # A different decision by the refined arithmetic must be checked too.
    original = tune._trial

    def switch(name, *args):
        d, labels, first = original(name, *args)
        if name == "refined":
            labels[0] = 4
        return d, labels, first

    monkeypatch.setattr(tune, "_trial", switch)
    with pytest.raises(ValueError, match="refined.*labels"):
        mr.tune_dictionary(a, x, values, max_label_change=0, **opts)
    accepted = mr.tune_dictionary(a, x, values, max_value_rmse=1, **opts)
    assert "parameter RMSE" in accepted.rejected["refined"]
    assert accepted.chosen.method == "compact"
    with torch.inference_mode():
        unversioned = a.clone()
    for source in (a.requires_grad_(), unversioned):
        plan = mr.tune_dictionary(source, x, max_label_change=1, **opts)
        assert "versioned" in plan.rejected["refined"]
