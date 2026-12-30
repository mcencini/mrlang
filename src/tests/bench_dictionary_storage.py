"""Measure retained dictionary table bytes after a CPU match and projection."""

import gc
import json
import resource
from time import perf_counter_ns
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _equation


def run(atoms, x, compact):
    gc.collect()
    with patch.object(
        _equation, "_exact_rows", _equation._exact_rows if compact else (lambda t: t)
    ):
        start = perf_counter_ns()
        d = mr.Dictionary(atoms)
        fit = d.match(x)
        result = d.project(x.clone())
        setup = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        d.match(x)
        d.project(x.clone())
        repeat = (perf_counter_ns() - start) / 1e6
    tensors = [d.atoms, d._unit, d._over]
    for along in (d._matched, d._projected_by):
        for table in along._tables:
            tensors.extend(table.of())
            for value in table._held.values():
                tensors.append(value[0] if isinstance(value, tuple) else value)
    held = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors
    }
    return (fit.index, fit.scale, result), dict(
        compact=compact,
        table_bytes=sum(held.values()),
        first_ms=setup,
        warm_ms=repeat,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def compare(n, k, complex_rows):
    gen = torch.Generator().manual_seed(254)
    dtype = torch.complex64 if complex_rows else torch.float32
    atoms = torch.randn(n, k, dtype=dtype, generator=gen)
    x = torch.randn(k, 64, dtype=torch.complex64, generator=gen)
    ref = None
    for compact in (False, True, True, False):
        out, row = run(atoms, x, compact)
        if ref is None:
            ref = out
        elif not all(torch.equal(a, b) for a, b in zip(ref, out, strict=True)):
            raise AssertionError("match or projection changed")
        yield dict(n=n, k=k, complex=complex_rows, **row)


def main():
    torch.set_num_threads(1)
    list(compare(512, 5, False))
    for n, k, complex_rows in (
        (37000, 5, False),
        (37000, 10, True),
        (300000, 5, False),
    ):
        for row in compare(n, k, complex_rows):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
