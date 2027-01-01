"""Offline checks for the fixed operator replay."""

from types import SimpleNamespace

import pytest
import torch

from bench import check_operator_device as replay

CPU = torch.device("cpu")


def test_storage_and_rebinding_survive_transfer():
    def fixture(label):
        _, op, _, steps = next(case for case in replay.cases() if case[0] == label)
        return replay.transfer(op, steps, CPU)

    op, _ = fixture("reverse")
    planes = [p._factors()[0].weights for _, row in op.terms for _, p in row.terms]
    assert len({w.untyped_storage().data_ptr() for w in planes}) == 1
    assert [w.storage_offset() // w.numel() for w in planes] == [1, 0, 4, 3]
    row, steps = fixture("row-bound")
    assert all(p._factors()[0].weights.is_meta for _, p in row.terms)
    last = [weights[-1] for _, _, weights in steps]
    assert len({w.untyped_storage().data_ptr() for w in last}) == 1
    assert [w.storage_offset() // w.numel() for w in last] == [2, 3, 2]


def test_writing_to_the_input_is_detected():
    def corrupt(x, out, add):
        out.add_(x) if add else out.copy_(x)
        x.zero_()

    x = torch.ones(3, dtype=torch.complex64)
    made = SimpleNamespace(ishape=x.shape, oshape=x.shape, _apply_native=corrupt)
    steps = [("fixed", x.cdouble(), None)]
    assert replay.compare(replay.DeviceWay(made, CPU), "corrupt", x, steps) == (2, 2)


def test_no_automatic_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="physical"):
        replay.check(torch.device("cuda"))


@pytest.mark.parametrize("names", [(), ("named",)])
def test_empty_or_unavailable_named_way_fails(monkeypatch, names):
    first = next(replay.cases())
    monkeypatch.setattr(replay, "cases", lambda: [first])
    monkeypatch.setattr(replay._composed, "_library", lambda device: object())
    monkeypatch.setattr(replay._composed, "ways", lambda *a, **kw: names)
    monkeypatch.setattr(replay._composed, "composed", lambda *a: "unavailable")
    assert replay.check(CPU) == 1
