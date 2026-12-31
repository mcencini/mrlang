"""Lossless host retention of single precision dictionary search rows."""

import mrlang as mr
import pytest
import torch
from mrlang import _equation


def test_exact_rows_exceptional_and_tail():
    rows = torch.zeros(65538, 1, dtype=torch.float64)
    rows[0] = -0.0
    rows[1] = -3.25
    out = _equation._exact_rows(rows)
    assert out.dtype == torch.float32
    assert torch.equal(out.double().view(torch.int64), rows.view(torch.int64))
    for value in (1 + 2**-40, 2**-128, 2**-160, 1e100):
        rows[-1] = value
        assert _equation._exact_rows(rows) is rows


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
def test_search_layouts(kind):
    rows = torch.randn(513, 5, generator=torch.Generator().manual_seed(254), dtype=kind)
    rows = (rows / rows.norm(dim=1, keepdim=True)).to(
        torch.complex128 if rows.is_complex() else torch.float64
    )
    table = _equation.Nearest(rows, True, False)
    cpu = torch.device("cpu")
    old = table.rows
    table.on(cpu, False)
    assert table.rows.dtype == torch.float32
    assert table.rows.nbytes * 2 == old.nbytes
    assert torch.equal(table.rows.double().view(torch.int64), old.view(torch.int64))
    # Rebuild through the same CPU ABI for the other layout.
    current, how = table.on(cpu, True)
    expected, control = _equation.Nearest(rows, True, False).on(cpu, True)
    assert how == control
    assert torch.equal(current.view(torch.int32), expected.view(torch.int32))
    wide = _equation.Nearest(rows, True, True)
    wide.on(cpu, False)
    assert wide.rows.dtype == torch.float64


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
def test_match_and_project(kind):
    gen = torch.Generator().manual_seed(254)
    rows = torch.randn(513, 5, dtype=kind, generator=gen)
    rows[1] = rows[0]
    x = torch.randn(5, 36, dtype=torch.complex64, generator=gen)
    x[:, 0] = rows[1]
    d = mr.Dictionary(rows)
    match = d.match(x)
    assert match.index[0] == 0
    search = next(t for t in d._matched._tables if isinstance(t, _equation.Nearest))
    assert search.rows.dtype == torch.float32
    projected = d.project(x.clone())
    ref = rows[match.index.long()].mT * match.scale
    torch.testing.assert_close(projected, ref, rtol=2e-6, atol=2e-6)
    assert search in d._projected_by._tables
    assert torch.equal(d.match(x).index, match.index)
    precise = d.match(x.cdouble())
    assert precise.index[0] == 0
    assert all(
        t.rows.dtype == torch.float64
        for t in d._found._tables
        if isinstance(t, _equation.Nearest)
    )


def test_unrepresentable_rows_and_failed_allocation(monkeypatch):
    cpu = torch.device("cpu")
    rows = torch.eye(64, dtype=torch.float64)
    rows[-1, -1] += 2**-40
    table = _equation.Nearest(rows, False, False)
    table.on(cpu, False)
    assert table.rows is rows

    def refuse(_):
        raise torch.OutOfMemoryError("no room for optional copy")

    monkeypatch.setattr(_equation, "_exact_rows", refuse)
    table = _equation.Nearest(rows, False, False)
    first, _ = table.on(cpu, False)
    assert table.rows is rows
    assert table.on(cpu, False)[0] is first


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.complex64, torch.float64, torch.complex128]
)
def test_private_normalization_preserves_input(dtype):
    g = torch.Generator().manual_seed(951)
    source = torch.randn(17, 5, dtype=dtype, generator=g)
    for atoms in (source, source.conj(), source[:1].expand(17, 5)):
        before = atoms.clone()
        dictionary = mr.Dictionary(atoms)
        wide = before.to(torch.complex128 if atoms.is_complex() else torch.float64)
        unit = wide / torch.linalg.vector_norm(wide, dim=1, keepdim=True)
        assert torch.equal(dictionary._unit, unit)
        assert torch.equal(atoms, before)
        assert dictionary._unit.data_ptr() != atoms.data_ptr()


def test_rejected_ordinary_calibration_releases_tables_before_compact(monkeypatch):
    import gc
    import weakref

    from mrlang import _tune_dictionary as tune

    g = torch.Generator().manual_seed(951)
    atoms = torch.randn(1024, 16, dtype=torch.complex64, generator=g)
    x = torch.randn(16, 65, dtype=torch.complex64, generator=g)
    original = tune._trial
    refs = []

    def probe(name, *args):
        if name == "compact":
            assert refs and all(ref() is None for ref in refs)
        d, index, elapsed = original(name, *args)
        if name == "ordinary":
            refs.extend(weakref.ref(t) for t in (d, d._unit, d._over))
            for table in d._matched._tables:
                refs.append(weakref.ref(table))
        return d, index, elapsed

    monkeypatch.setattr(tune, "_trial", probe)
    enabled = gc.isenabled()
    gc.disable()
    try:
        # Permit the ordinary lower bound so full preparation is needed.
        # Its formula tables then make the actual retained size too large.
        cap = 3 * atoms.nbytes + 8 * len(atoms)
        plan = mr.tune_dictionary(
            atoms, x, projections=1, max_label_change=0.25, budget=cap
        )
        assert plan.chosen.method == "compact"
        assert plan.trials[0].method == "ordinary"
        assert plan.trials[0].retained_bytes > cap
        assert plan.chosen.changed_fraction is not None
    finally:
        if enabled:
            gc.enable()
