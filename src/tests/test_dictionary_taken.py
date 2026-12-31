"""CPU layout and ownership of the selected complex atoms."""

import mrlang as mr
import pytest
import torch
from mrlang import _equation


@pytest.mark.parametrize("k", [4, 5])
def test_shared_rows_and_projection_gradient(k):
    gen = torch.Generator().manual_seed(1254)
    atoms = torch.randn(513, k, dtype=torch.complex64, generator=gen)
    x = torch.randn(k, 21, dtype=torch.complex64, generator=gen)
    probe = torch.randn(k, 21, dtype=torch.complex64, generator=gen)
    d = mr.Dictionary(atoms)
    fit = d.match(x)
    table = next(
        t
        for t in d._matched._tables
        if isinstance(t, _equation.Taken) and t.numbers.is_complex()
    )
    assert (
        table.of()[0].untyped_storage().data_ptr()
        == d._unit.untyped_storage().data_ptr()
    )
    assert table.sizes() == (len(d), 1, 2 * k)
    before = torch.cat([d._unit.real, d._unit.imag], 1)
    expected = torch.nn.functional.pad(before, (0, -(2 * k) % 4)).contiguous().float()
    packed = table.on(x.device)
    assert torch.equal(packed.view(torch.int32), expected.view(torch.int32))
    v = x.clone().requires_grad_()
    out = mr.priors.InDictionary(d).prox(v, 1.0)
    (grad,) = torch.autograd.grad(out, v, probe)
    assert table in d._projected._tables
    assert table in d._projected_by._tables
    unit = d._unit[fit.index.long()].cfloat().mT
    want = unit * (unit.conj() * probe).sum(0)
    torch.testing.assert_close(grad, want, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("oversized", [True, False])
def test_snapshot_of_other_complex_rows(oversized):
    rows = torch.randn(
        31, 4, dtype=torch.complex128, generator=torch.Generator().manual_seed(255)
    )
    source = rows[:30] if oversized else rows.clone()
    image = torch.randn(6, 1)
    # Only the designated tensor with its own storage may be shared.
    nodes, _ = _equation.read(
        lambda x: source[x[..., 0].long()],
        image,
        immutable_rows=source if oversized else rows,
    )
    table = nodes.tables[0]
    expected = torch.cat((source.real, source.imag), 1)
    source.zero_()
    assert torch.equal(table.numbers, expected)
