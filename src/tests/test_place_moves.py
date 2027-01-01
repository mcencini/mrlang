"""Checked slot arguments for a line kernel inside a repeated solve."""

from types import SimpleNamespace

import mrlang as mr
import pytest
import torch
from mrlang import _call, _native


@pytest.mark.parametrize("entry", (8, 16))
def test_strided_argument_and_scalar(entry):
    image = (7, 3, 5)
    x = torch.randn(7, 5, 3).transpose(1, 2)
    a = _call.blank(image)
    b = _call.memref(x)
    slot = len(a) + len(b) + 1
    w = ((), (3, 0, 4, x.data_ptr()))
    words = tuple(a + [2] + b + a)
    plan = _call.extension().place_moves
    moves = plan(words, slot, 3, 7, w, entry)
    for i in range(7):
        row = [1 if m == -1 else v + i * m for v, m in zip(words, moves, strict=True)]
        assert row[0] == row[slot] == entry * 15 * i
        assert row[3] == row[slot + 3] == 1
        assert row[len(a)] == 2
        assert row[len(a) + 1 : slot] == _call.memref(x[i : i + 1])
    for damaged in (words[:-1], words + (0,)):
        assert not plan(damaged, slot, 3, 7, w, entry)
    assert not plan(words, slot, 3, 7, ((), (3, 3, 4, x.data_ptr())), entry)
    corrupt = list(words)
    corrupt[len(a) + 7] = 2**62
    assert not plan(tuple(corrupt), slot, 3, 7, w, entry)


def test_same_address_cannot_alias_different_place_axes():
    g = torch.Generator().manual_seed(151)
    x = torch.randn(7, 3, 5, generator=g)
    y = torch.randn(x.shape, dtype=torch.complex64, generator=g)
    blank = _call.blank(x.shape)
    data = blank + 2 * _call.memref(x)
    weight = mr.Diagonal(x, x.shape)
    step = SimpleNamespace(op=weight @ mr.FFT(x.shape, (-1,)) @ weight, weights=(x, x))
    moves = _native._moves(step, data + blank, len(data), 8)
    assert moves[len(blank)] == moves[2 * len(blank)] == 60
    for a, b in ((x, x[:1]), (x[:1], x)):
        lhs, rhs = mr.Diagonal(a, x.shape), mr.Diagonal(b, x.shape)
        op = lhs @ mr.FFT(x.shape, (-1,)) @ rhs
        step = SimpleNamespace(op=op, weights=(a, b))
        words = _call.blank(x.shape) + _call.memref(a) + _call.memref(b)
        assert _native._moves(step, words + _call.blank(x.shape), len(words), 8) is None
        ref = a * torch.fft.fftshift(
            torch.fft.fft(torch.fft.ifftshift(b * y, dim=-1), norm="ortho"), dim=-1
        )
        torch.testing.assert_close(op(y), ref, atol=2e-6, rtol=2e-6)


def test_partitions():
    plan = _call.extension().block_offsets
    assert tuple(plan((1, 5, 3), 1, ((2, 3), (3, 3)))) == (0, 6)
    assert tuple(plan((2, 3), -1, ((2, 3), (2, 3)))) == (0, 0)
    for sizes in (((1, 3), (3, 3)), ((3, 3), (3, 3)), ((2**62, 3), (1, 3))):
        assert not plan((5, 3), 0, sizes)
    assert not plan((2, 3), 1, ((2, 1), (2, 2)))
