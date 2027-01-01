"""Portable replay of tile math plus the identical native checks on a CUDA build."""

import mrlang as mr
import pytest
import torch
from mrlang import _equation

from bench.dictionary_cuda import (
    CAP,
    FORMATS,
    Screen,
    arithmetic,
    audit,
    contract,
    padded,
)

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(params=DEVICES)
def device(request, monkeypatch):
    monkeypatch.setattr(_equation.Nearest, "whole", 1)
    if request.param == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("native BF16 needs Ampere or newer")
    with arithmetic():
        yield request.param


@pytest.mark.parametrize("mode", FORMATS)
@pytest.mark.parametrize("rows,rank,batch", [(9, 1, 1), (513, 31, 17), (67, 512, 3)])
def test_scores_and_bounds(device, mode, rows, rank, batch):
    g = torch.Generator().manual_seed(751)
    d = mr.Dictionary(torch.randn(rows, rank, generator=g, dtype=torch.complex64))
    x = torch.randn(rank, batch, generator=g, dtype=torch.complex64).to(device)
    x[:, 0] = d.atoms[-1].to(device) * (-2 + 0.6j)
    screen = Screen(d, mode, device)
    got = screen.match(x)
    assert got["fallback"].all()
    assert torch.equal(got["final"], d.match(x).index)
    if rank == 1:  # every normalized row has the same mathematical magnitude
        return
    assert got["final"][0] == rows - 1
    q = x.T.cdouble()
    q /= q.norm(dim=1, keepdim=True)
    full = (d._unit.to(device).conj() @ q.T).abs()
    omitted = full.scatter(0, got["prefix"], -1).max(dim=0).values
    assert (omitted <= got["ceiling"]).all()
    trial = screen.match(x, exact=False)
    assert torch.equal(trial["final"], got["final"])
    torch.testing.assert_close(trial["scale"], got["scale"], atol=2e-6, rtol=2e-5)
    assert not trial["fallback"][0]
    checked = audit(d.atoms, x, trial)
    assert checked["ceiling_violations"] == 0
    assert checked["min_accepted_slack"] >= 0
    # A missing error allowance cannot be hidden behind successful FP32 recovery.
    trial["ceiling"][0] = 0
    assert audit(d.atoms, x, trial)["accepted_violations"] == 1


@pytest.mark.parametrize("mode", FORMATS)
def test_equal_center_and_hidden_winner(device, mode):
    # A true winner past the prefix and a duplicate at the end. First logical ID wins.
    atoms = torch.zeros(513, 4, dtype=torch.complex64)
    atoms[:, 0] = 1
    atoms[511:, 1] = 0.0008
    x = torch.stack([atoms[511] * 1j, torch.zeros_like(atoms[0]), atoms[0]], 1).to(
        device
    )
    table = mr.Dictionary(atoms)
    result = Screen(table, mode, device).match(x, exact=False)
    assert result["fallback"].all()
    assert torch.equal(result["final"], table.match(x).index)
    assert result["final"].tolist() == [511, 0, 0]
    checked = audit(atoms, x, result)
    assert checked["ceiling_violations"] == 0
    assert checked["min_accepted_slack"] is None
    if mode == "int8":
        assert result["prefix"][:, 0].tolist() == list(range(CAP))
        assert result["fixed"][0] == 0


@pytest.mark.parametrize("mode", FORMATS)
def test_wide_accumulator(device, mode):
    # At maximum admitted rank the integer sum still fits FP32 exactly.
    data = torch.full((32, 1024), 127, dtype=FORMATS[mode], device=device)
    product = contract(data, data.T)
    torch.testing.assert_close(
        product, torch.full_like(product, 1024 * 127**2), atol=0, rtol=0
    )


def test_shape_and_storage_guards(device):
    with pytest.raises(ValueError):
        Screen(mr.Dictionary(torch.ones(9, 513, dtype=torch.complex64)), "int8", device)
    screen = Screen(
        mr.Dictionary(torch.ones(9, 3, dtype=torch.complex64)), "int8", device
    )
    for x in [
        torch.ones(3, 0),
        torch.ones(3, 65),
        torch.ones(2, 1),
        torch.full((3, 1), float("inf")),
    ]:
        with pytest.raises(ValueError):
            screen.match(x.cfloat().to(device))
    assert padded(torch.ones(1, 62)).shape == (1, 64)


def test_wide_arithmetic_preserves_independent_matmul_controls():
    backend = torch.backends.cuda.matmul
    if not hasattr(backend, "allow_fp16_reduced_precision_reduction_split_k"):
        pytest.skip("this PyTorch has no independent split-K setting")
    names = [f"allow_{fmt}_reduced_precision_reduction" for fmt in ("fp16", "bf16")]

    def reductions():
        return [(getattr(backend, n), getattr(backend, n + "_split_k")) for n in names]

    saved = reductions()
    precision, accumulation = backend.fp32_precision, backend.allow_fp16_accumulation
    try:
        backend.fp32_precision = "tf32"
        backend.allow_fp16_accumulation = True
        setattr(backend, names[0], (False, False))
        setattr(backend, names[1], (True, True))
        with pytest.raises(RuntimeError, match="abort"), torch.autocast("cpu"):
            with arithmetic():
                assert backend.fp32_precision == "ieee"
                assert not backend.allow_fp16_accumulation
                assert reductions() == [(False, False), (False, True)]
                x = torch.eye(32)
                assert contract(x, x).dtype == torch.float32
                raise RuntimeError("abort")
        assert backend.fp32_precision == "tf32"
        assert backend.allow_fp16_accumulation
        assert reductions() == [(False, False), (True, True)]
    finally:
        backend.fp32_precision = precision
        backend.allow_fp16_accumulation = accumulation
        for n, value in zip(names, saved, strict=True):
            setattr(backend, n, value)
