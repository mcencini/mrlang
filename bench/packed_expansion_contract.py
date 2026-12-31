"""CPU arithmetic audit of main 38c2b550, no installed MRLang required.

The three helpers below are transcribed from _linop.py, _mix_solve.py and
_least_squares.py at that commit. Mix is a capture stub, NOT the runtime.
Checks values and structural storage of the returned expanded view only.
"""
import itertools
import math
from types import SimpleNamespace

import torch


def _once(w: torch.Tensor, first: int = 0) -> torch.Tensor:
    for d in range(first, w.dim()):
        if w.stride(d) == 0 and w.shape[d] > 1:
            w = w.narrow(d, 0, 1)
    return w


def matrix_layout(weights):
    trailing = range(2 - weights.ndim, 0)
    varying = tuple(i for i in trailing if weights.stride(i) != 0)
    index = tuple(slice(None) if i in varying else 0 for i in trailing)
    return weights[(slice(None), slice(None), *index)], varying


def as_given(matrix):
    return matrix.weights


def Mix(weights, ishape, *, axis):
    return SimpleNamespace(weights=weights, ishape=ishape, axis=axis)


def _expand_packed(matrix):
    source = as_given(matrix)
    w = _once(source, 1)
    n = matrix.ishape[matrix.axis]
    dense = w.new_empty(n, n, *w.shape[1:])
    for j in range(n):
        start = j * (j + 1) // 2
        column = w[start : start + j + 1]
        dense[: j + 1, j].copy_(column)
        dense[j, :j].copy_(column[:j].conj())
    return Mix(dense.expand(n, n, *source.shape[1:]), matrix.ishape, axis=matrix.axis)


def run():
    gen = torch.Generator().manual_seed(951)
    cases = 0
    for n, dtype, mask, prefix in itertools.product(
        (2, 3, 5), (torch.float32, torch.complex64),
        itertools.product((False, True), repeat=3), ((), (2,))
    ):
        trail = (3, 4, 5)
        compact = tuple(d if vary else 1 for d, vary in zip(trail, mask))
        w = torch.randn(n, n, *compact, dtype=dtype, generator=gen)
        w = w + w.transpose(0, 1).conj()
        triangle = torch.stack([w[i, j] for j in range(n) for i in range(j+1)])
        source = triangle.expand(-1, *trail)
        matrix = SimpleNamespace(weights=source, ishape=(*prefix, n, *trail), axis=len(prefix))
        got = _expand_packed(matrix)
        expected = w.expand(n, n, *trail)
        assert torch.equal(got.weights, expected)
        assert got.ishape == matrix.ishape and got.axis == matrix.axis
        compact_view, _ = matrix_layout(source.unsqueeze(1))
        estimated = math.prod(compact_view.shape[2:]) * n*n*source.element_size()
        actual = got.weights.untyped_storage().nbytes()
        assert actual == estimated == math.prod(compact)*n*n*source.element_size()
        assert torch.equal(source, triangle.expand_as(source))
        for k, vary in enumerate(mask):
            assert (got.weights.stride(k+2) != 0) == vary
        cases += 1
    print(f'{cases} exact value/shape/stride/expansion-storage controls passed')


if __name__ == '__main__':
    run()
