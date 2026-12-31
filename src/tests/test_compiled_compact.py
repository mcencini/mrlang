"""Deployment of rounded directions through ordinary CPU formula programs."""

import weakref

import mrlang as mr
import pytest
import torch
from mrlang import _equation, _formula


@pytest.mark.parametrize(
    "kind,signal",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.complex64),
        (torch.complex64, torch.complex64),
    ],
)
def test_formula_and_saved_label(kind, signal, monkeypatch):
    # Verify ownership on a cold cache regardless of earlier parameter lifetimes.
    monkeypatch.setattr(_equation, "_TABLES", weakref.WeakValueDictionary())
    gen = torch.Generator().manual_seed(254)
    atoms = torch.randn(1025, 5, dtype=kind, generator=gen)
    values = torch.arange(len(atoms) * 2).view(-1, 2)
    src = mr.CompactDictionary(atoms, values)
    codes = weakref.ref(src._codes)
    d = src.compile()
    del src
    assert codes() is None

    # Decode independently in double and use an exhaustive correlation.
    raw = atoms.to(torch.complex128 if atoms.is_complex() else torch.float64)
    size = raw.norm(dim=1, keepdim=True)
    unit = raw / size
    if unit.is_complex():
        unit = torch.view_as_complex(torch.view_as_real(unit).half().double())
    else:
        unit = unit.half().double()
    unit = unit.cdouble() / unit.norm(dim=1, keepdim=True)
    x = torch.randn(3, 17, 5, dtype=signal, generator=gen).transpose(1, 2).conj()
    z = x.movedim(1, -1).cdouble()
    at = (z @ unit.mH).abs().argmax(-1)
    row = unit[at]
    scale = (row.conj() * z).sum(-1)
    expected = (row * scale[..., None]).movedim(-1, 1)
    calls = []
    run = _formula.Formula._run

    def track(formula, *args, **kwargs):
        calls.append(tuple(type(t) for t in formula.tables))
        return run(formula, *args, **kwargs)

    monkeypatch.setattr(_formula.Formula, "_run", track)
    fit = d.match(x, 1)
    assert calls == [(_equation.Nearest, _equation.Taken, _equation.Taken)]
    assert d._matched._tables[1].numbers.data_ptr() == d._unit.data_ptr()
    assert fit.index.dtype == torch.int32
    assert torch.equal(fit.index, at)
    assert torch.equal(fit.values, values[at].movedim(-1, 0))
    torch.testing.assert_close(
        fit.scale.cdouble(), scale / size[at, 0], atol=2e-6, rtol=2e-6
    )
    buf = x.clone().contiguous()
    assert d.project(buf, -2) is buf
    torch.testing.assert_close(buf.cdouble(), expected, atol=2e-6, rtol=2e-6)
    assert calls[1:] == [(_equation.Nearest, _equation.Taken)]
    assert d._matched._tables[0] is d._projected_by._tables[0]

    prior = mr.priors.InDictionary(d, axis=-2)
    v = torch.randn(x.shape, dtype=signal, generator=gen)
    u = row.movedim(-1, 1)
    target = u * (u.conj() * v).sum(1, keepdim=True)
    x = x.requires_grad_()
    out = prior.prox(x, 1.0)
    (grad,) = torch.autograd.grad(out, x, v)
    torch.testing.assert_close(grad.cdouble(), target, atol=2e-6, rtol=2e-6)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, v)
        jvp = torch.autograd.forward_ad.unpack_dual(prior.prox(dual, 1.0)).tangent
        torch.testing.assert_close(jvp.cdouble(), target, atol=2e-6, rtol=2e-6)
    assert calls[2:] == [(_equation.Nearest, _equation.Taken), (_equation.Taken,)] * 2


@pytest.mark.parametrize("n", [3, 513])
def test_ties_tiny_and_empty(n):
    rows = torch.tensor([[1.0, 0.0]]).repeat(n, 1)
    rows[1] = torch.tensor([0.0, -2.0])
    rows[-1] = torch.tensor([0.0, 1.0])
    d = mr.CompactDictionary(rows, torch.zeros(n, 2)).compile()
    found = d.match(torch.tensor([[0.0, 0.0, 0.0], [0.0, 2j, 1e-27j]]))
    assert found.index.tolist() == [0, 1, 1]
    torch.testing.assert_close(
        found.scale, torch.tensor([0.0, -1j, -5e-28j]), atol=0.0, rtol=1e-6
    )
    assert d.match(torch.empty(2, 0)).values.shape == (2, 0)
    assert d.match(torch.ones(2)).index.ndim == 0


def test_rejections():
    rows = torch.eye(3, dtype=torch.complex64)
    d = mr.CompactDictionary(rows).compile()
    with pytest.raises(ValueError, match="real"):
        d.match(torch.ones(3))
    with pytest.raises(TypeError, match="CPU"):
        d.match(torch.ones(3, dtype=torch.complex128))
    with pytest.raises(ValueError, match="finite"):
        d.project(torch.full((3,), torch.inf, dtype=torch.complex64))
    with pytest.raises(NotImplementedError, match="unrefined"):
        mr.RefinedDictionary(rows).compile()


def test_long_signal_selection_checks_retention_and_labels():
    from mrlang._tune_dictionary import retained_bytes

    gen = torch.Generator().manual_seed(920)
    atoms = torch.randn(513, 12, generator=gen)
    atoms[1::2] = atoms[:-1:2] + 1e-5 * atoms[1::2]
    x = torch.randn(12, 65, generator=gen)
    saved = x.clone()
    plan = mr.tune_dictionary(atoms, x, projections=1, max_label_change=0)
    trial = next(t for t in plan.trials if t.method == "compiled")
    assert trial.changed_fraction > 0
    assert "labels" in plan.rejected["compiled"]
    d = mr.CompactDictionary(atoms).compile()
    d.match(x)
    d.project(x.clone())
    assert retained_bytes(d) == trial.retained_bytes
    assert trial.retained_bytes > atoms.nbytes + 4 * len(atoms)
    # Release the separately deployed plan before calibrating again.
    # Otherwise its shared TAKEN can keep a second unit allocation live.
    shared = mr.tune_dictionary(
        atoms, x, projections=1, max_label_change=1, budget=trial.retained_bytes
    )
    assert "retained bytes" in shared.rejected["compiled"]
    del d, shared
    opts = dict(projections=1, max_label_change=trial.changed_fraction)
    below = mr.tune_dictionary(atoms, x, budget=trial.retained_bytes - 1, **opts)
    assert "retained bytes" in below.rejected["compiled"]
    at = mr.tune_dictionary(atoms, x, budget=trial.retained_bytes, **opts)
    assert "compiled" not in at.rejected
    assert torch.equal(x, saved)


def test_equal_live_dictionaries_share_decoded_rows(monkeypatch):
    monkeypatch.setattr(_equation, "_TABLES", weakref.WeakValueDictionary())
    gen = torch.Generator().manual_seed(151970)
    atoms = torch.randn(103, 5, generator=gen)
    values = torch.arange(len(atoms)).view(-1, 1)
    first, second = (
        mr.CompactDictionary(atoms.clone(), values).compile() for _ in range(2)
    )
    x = torch.randn(5, 7, generator=gen)
    expected = first.match(x)
    got = second.match(x.cfloat())
    assert torch.equal(expected.index, got.index)
    assert first._unit.data_ptr() != second._unit.data_ptr()
    assert first._matched._tables[1] is second._matched._tables[1]
    assert second._matched._tables[1].numbers.data_ptr() == first._unit.data_ptr()
