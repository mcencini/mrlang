"""Measure reference sharing for complex dictionary atoms on CPU."""

import json
from unittest.mock import patch

import torch
from bench_dictionary_storage import run
from mrlang import _equation


def compare(n, k, complex_rows):
    gen = torch.Generator().manual_seed(254)
    dtype = torch.complex64 if complex_rows else torch.float32
    atoms = torch.randn(n, k, dtype=dtype, generator=gen)
    x = torch.randn(k, 64, dtype=torch.complex64, generator=gen)
    read = _equation.read

    def separate(model, x, *, immutable_rows=None):
        return read(model, x)

    ref = None
    for shared in (False, True, True, False):
        with patch.object(_equation, "read", read if shared else separate):
            out, row = run(atoms, x, True)
        if ref is None:
            ref = out
        elif not all(torch.equal(a, b) for a, b in zip(ref, out, strict=True)):
            raise AssertionError("match or projection changed")
        yield dict(n=n, k=k, complex=complex_rows, shared=shared, **row)


def main():
    torch.set_num_threads(1)
    list(compare(512, 5, True))
    for n, k, complex_rows in (
        (37000, 5, False),
        (37000, 5, True),
        (37000, 10, True),
        (300000, 5, True),
    ):
        for row in compare(n, k, complex_rows):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
