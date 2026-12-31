"""Fresh CPU development witnesses for cross-cutting transformation guards."""

import math
from dataclasses import replace

import pytest
import torch
from test_stencil import compiler  # noqa: F401

import mrlang as mr
from mrlang._operator_precision import _choices, _stage


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("edges", [("zero", "clamp"), ("periodic", "zero")])
def test_partitioned_energy_against_matrix_differential(edges):
    # Dense position matrices accumulate collisions at clamped edges.
    gen = torch.Generator().manual_seed(173073)
    shape = (11, 5)
    shifts = [(0, 0), (-2, 1), (1, -1), (-1, 2)]
    x = torch.randn(*shape[::-1], generator=gen, dtype=torch.cdouble).T.requires_grad_()
    w = (
        torch.randn(len(shifts), *shape, generator=gen, dtype=torch.double) / 3
    ).requires_grad_()
    dw = torch.randn(w.shape, generator=gen, dtype=w.dtype)
    plan = mr.plan_stencil_steps(
        x, w, shifts, boundary=edges, parts=3, block=3, steps=5, reduction="energy"
    )
    assert plan.chosen.halo_bytes > 0
    energy = plan(x)
    gx, gw = torch.autograd.grad(energy, (x, w), create_graph=True)
    mixed = torch.autograd.grad((gw * dw).sum(), x)[0]

    n = math.prod(shape)
    eye = torch.eye(n, dtype=torch.cdouble)
    grids = torch.meshgrid(*(torch.arange(k) for k in shape), indexing="ij")
    maps = []
    for shift in shifts:
        valid = torch.ones(shape, dtype=torch.bool)
        address = torch.zeros(shape, dtype=torch.long)
        for grid, delta, k, edge in zip(grids, shift, shape, edges, strict=True):
            i = grid + delta
            if edge == "zero":
                valid &= (i >= 0) & (i < k)
            address = k * address + (i % k if edge == "periodic" else i.clamp(0, k - 1))
        maps.append(eye[address.flatten()] * valid.flatten()[:, None])
    gather = torch.stack(maps)
    a = (w.detach().reshape(len(shifts), n, 1) * gather).sum(0)
    da = (dw.reshape(len(shifts), n, 1) * gather).sum(0)
    powers = [torch.linalg.matrix_power(a, i) for i in range(6)]
    b = powers[-1]
    db = sum(powers[i] @ da @ powers[4 - i] for i in range(5))
    y = b @ x.detach().flatten()
    dy = db @ x.detach().flatten()
    for got, want in [
        (energy, y.abs().square().sum() / 2),
        (gx.flatten(), b.mH @ y),
        ((gw * dw).sum(), torch.vdot(y, dy).real),
        (mixed.flatten(), db.mH @ y + b.mH @ dy),
    ]:
        torch.testing.assert_close(got, want, rtol=2e-11, atol=2e-11)


def test_component_compatibility_and_pinned_methods():
    shape = (5, 3, 7)
    gen = torch.Generator().manual_seed(173074)
    x = torch.randint(-5, 6, shape, generator=gen).cfloat()
    x.imag = torch.randint(-4, 5, shape, generator=gen).float()
    grad = mr.Gradient(shape, axes=(2, 1, 0, 0), scales=(-2, 0, 1, 0.5))
    rhs = sum(
        k * (2 * x - x.roll(1, axis) - x.roll(-1, axis))
        for axis, k in [(2, 4), (0, 1.25)]
    )
    p = mr.PeriodicPoisson(grad, rhs, gauge="mean", mean=x.mean((0, 2)))
    d = mr.solve(p)
    assert d.result.nullity == 3
    torch.testing.assert_close(d.x, x, rtol=1e-5, atol=2e-6)
    for method in ["cg", "lsmr", "lsqr"]:
        with pytest.raises(ValueError, match="direct"):
            mr.solve(p, method=method)
    bad = rhs.clone()
    bad[0, :2, 0] += torch.tensor([1j, -1j])
    assert bad.sum() == 0
    with pytest.raises(ValueError, match="incompatible"):
        mr.solve(replace(p, data=bad))


@pytest.mark.parametrize("policy", ["highest", "high"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_screen_retains_winners_across_tiles(policy, dtype, monkeypatch):
    gen = torch.Generator().manual_seed(173076)
    atoms = torch.randn(1541, 9, generator=gen, dtype=dtype)
    atoms[513] = atoms[-1]
    atoms[0] = atoms[-1] + 1e-4 * atoms[1]
    d = mr.RefinedDictionary(atoms)
    original = d._original
    seen = []

    def observe(ids):
        seen.append(ids.clone())
        return original(ids)

    monkeypatch.setattr(d, "_original", observe)
    directions = atoms.cdouble() / atoms.cdouble().norm(dim=1, keepdim=True)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(policy)
        for query in [atoms[-1], atoms[16] * 1e-37, atoms[1018] * 1e34, atoms[0] * 0]:
            seen.clear()
            got = d._best(query[None])
            scores = (directions.conj() * query.cdouble()).sum(1).abs()
            winners = (scores == scores.max()).nonzero().flatten()
            ids = torch.cat(seen)
            assert torch.isin(winners, ids).all()
            assert got.item() == winners[0]
            if policy == "high":
                assert torch.equal(ids.sort().values, torch.arange(len(atoms)))
            elif query.abs().max() > 0:
                assert len(ids) < len(atoms)
    finally:
        torch.set_float32_matmul_precision(previous)


def test_rectangular_sampled_block_recovery():
    gen = torch.Generator().manual_seed(173077)
    shape = (2, 3, 5)
    w = torch.randn(4, *shape, generator=gen, dtype=torch.cfloat)
    w[:, 1] = 0.6j * w[:, 0] + 0.4 * w[:, 1]
    mask = torch.randn(4, 3, 5, generator=gen, dtype=torch.cfloat)
    mask[:, 1, ::2] = 0
    data = torch.randn(mask.shape, generator=gen, dtype=torch.cfloat)
    mix = mr.Mix(w, shape, axis=0)
    a = mr.Diagonal(mask) @ mr.FFT(mix.oshape, axes=(1, 2)) @ mix
    task = mr.LeastSquares(a, data, damp=0.5)

    # Assemble rows indexed by coil and sampled frequency directly.
    y, x = torch.meshgrid(torch.arange(-1, 2), torch.arange(-2, 3), indexing="ij")
    y, x = y.flatten().double(), x.flatten().double()
    phase = torch.outer(y, y) / 3 + torch.outer(x, x) / 5
    fourier = torch.exp(-2j * torch.pi * phase) / math.sqrt(15)
    dense = torch.einsum(
        "ru,uv,rfv->rufv", mask.cdouble().flatten(1), fourier, w.cdouble().flatten(2)
    ).reshape(60, 30)
    h = dense.mH @ dense + task.damp**2 * torch.eye(30)
    rhs = dense.mH @ data.flatten().cdouble()
    expected = torch.linalg.solve(h, rhs)
    for pin in ["field_split", "schur"]:
        d = mr.solve(task, method="cg", precond=pin, check=1, iters=250)
        recovered = d.x.flatten().cdouble()
        assert (h @ recovered - rhs).norm() < 1e-5 * rhs.norm()
        assert (recovered - expected).norm() < 1e-4 * expected.norm()


def test_tight_complex_storage_bound():
    gen = torch.Generator().manual_seed(173075)
    d = torch.randn(7, 5, generator=gen, dtype=torch.cfloat).T
    op = mr.Diagonal(d)

    # Inspect the complete candidate set before kernel binding. In particular
    # a tight storage cap must never reintroduce a numerically illegal choice.
    groups, _ = _stage(op, None)
    rounded = torch.view_as_complex(torch.view_as_real(d).bfloat16().float())
    difference = (d.cdouble() - rounded.cdouble()).abs().max().item()
    narrow, full = list(_choices(groups, 1, d.nbytes, None))
    flags, bound = narrow
    assert flags == (True,) and 0 < difference <= bound
    assert full == ((False,), 0.0)
    tight = math.nextafter(bound, 0)
    assert list(_choices(groups, tight, d.nbytes, None)) == [full]
    assert list(_choices(groups, tight, d.nbytes // 2, None)) == []
    assert list(_choices(groups, bound, d.nbytes // 2, None)) == [narrow]

    # Public replay includes backend binding and generated CPU execution.
    compact = mr.plan_precision(op, max_error=bound, max_bytes=d.nbytes // 2)
    wide = mr.plan_precision(op, max_error=tight)
    assert compact.weights[0].storage == torch.bfloat16
    assert compact.error_bound == bound and compact.retained_bytes == d.nbytes // 2
    assert wide.weights[0].storage == torch.complex64 and wide.error_bound == 0
    x = torch.ones_like(d)
    for plan, expected in [(compact, rounded), (wide, d)]:
        torch.testing.assert_close(plan.operator(x), expected, rtol=1e-6, atol=1e-7)
