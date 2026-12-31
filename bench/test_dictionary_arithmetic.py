"""OneDNN dictionary ranking, bounded fallback and cancellation checks."""

import mrlang as mr
import pytest
import torch
from mrlang import _equation

from bench.dictionary_arithmetic import (
    BATCH,
    CAP,
    FORMATS,
    TILE,
    Screen,
    fixture,
    pack,
    split,
)
from bench.test_subspace_arithmetic import lib  # noqa: F401


@pytest.fixture(autouse=True)
def exhaustive(monkeypatch):
    monkeypatch.setattr(_equation.Nearest, "whole", 1)


@pytest.mark.parametrize("mode", FORMATS)
def test_ranking_and_guard(lib, mode):  # noqa: F811
    a, x = fixture("random", 2 * TILE)
    # Force the winner into the second tile with an arbitrary complex phase.
    x[:, 0] = a[-1] * (0.3 - 0.7j)
    d = mr.Dictionary(a)
    screen = Screen(lib, d, mode)
    ref = d.match(x)
    got = screen.match(x)
    assert got["final"][0] == len(a) - 1
    assert torch.equal(got["final"], ref.index)
    assert not got["fallback"].any()

    q = x.mT.cdouble()
    q /= q.norm(dim=1, keepdim=True)
    ids, scores, _ = screen._ranking(q)
    code = pack(split(q), FORMATS[mode])[0]

    # Check retained scores independently with complex128 arithmetic.
    def decode(rows):
        z = torch.complex(*rows.double().chunk(2, dim=-1))
        return z / z.norm(dim=-1, keepdim=True)

    oracle = (decode(screen.code[ids]).conj() * decode(code)).sum(-1).abs()
    torch.testing.assert_close(scores.double(), oracle, rtol=3e-6, atol=2e-6)


@pytest.mark.parametrize("mode", FORMATS)
def test_near_and_exact_ties(lib, mode):  # noqa: F811
    a, x = fixture("cluster", 2 * TILE)
    x[:, 0] = 0
    d = mr.Dictionary(a)
    out = Screen(lib, d, mode).match(x)
    assert out["fallback"].all()
    assert out["final"][0] == 0
    assert torch.equal(out["final"], d.match(x).index)
    assert (out["fixed"] != out["final"]).any()
    # Exact tied rows spanning tiles must preserve original order.
    a[:] = a[0].clone()
    d = mr.Dictionary(a)
    out = Screen(lib, d, mode).match(x)
    assert out["fallback"].all() and out["tie"].all()
    assert not out["final"].any()
    assert torch.equal(out["prefix"][:, 0], torch.arange(CAP))


def test_int8_maximum_and_negative_controls(lib):  # noqa: F811
    a = torch.full((TILE, 512), 1 + 1j, dtype=torch.complex64)
    op = Screen(lib, mr.Dictionary(a), "int8")
    q = a[:BATCH].cdouble()
    q /= q.norm(dim=1, keepdim=True)
    _, scores, _ = op._ranking(q)
    assert op.code.eq(127).all()
    torch.testing.assert_close(scores, torch.ones_like(scores))
    with pytest.raises(ValueError, match="complete"):
        Screen(lib, mr.Dictionary(a[:-1]), "int8")
    with pytest.raises(ValueError, match="complete"):
        Screen(lib, mr.Dictionary(torch.cat((a, a[:, :1]), 1)), "int8")
    with pytest.raises(ValueError, match="storage"):
        op._ranking(q[:-1])
    for bad in (q.mT.cfloat().requires_grad_(), q.mT, q.mT.cfloat() * float("inf")):
        with pytest.raises(ValueError, match="fixed finite"):
            op.match(bad)
