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
