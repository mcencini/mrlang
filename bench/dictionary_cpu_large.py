"""Measure multi-tile CPU NEAREST execution and old grouped search."""

import json
from time import perf_counter_ns

import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_cpu_lanes import Grouped, measure
from bench.dictionary_cpu_reuse import equal
from bench.dictionary_cpu_storage import retained


@torch.no_grad()
def direct(complex_rows, queries):
    gen = torch.Generator().manual_seed(254)
    dtype = torch.complex64 if complex_rows else torch.float32
    atoms = torch.randn(37000, 5, dtype=dtype, generator=gen)
    paths = dict(
        grouped=Grouped(atoms, native=True), lanes=CompactDictionary(atoms, native=True)
    )
    assert paths["lanes"]._stream
    x = torch.randn(5, queries, dtype=torch.complex64, generator=gen)
    times = {key: [] for key in paths}
    ref = None
    for trial in range(7):
        for name in paths if trial % 2 == 0 else reversed(paths):
            d = paths[name]
            y = x.clone()
            start = perf_counter_ns()
            fit = d.match(x)
            d.project(y)
            ms = (perf_counter_ns() - start) / 1e6
            result = fit.index, fit.scale, y
            if ref is None:
                ref = result
            elif not all(equal(a, b) for a, b in zip(result, ref, strict=True)):
                raise AssertionError("match or projection changed")
            if trial:
                times[name].append(ms)
    return dict(
        count=len(atoms),
        complex=complex_rows,
        queries=queries,
        exact=True,
        ms=times,
        retained={name: retained(d) for name, d in paths.items()},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for count in (1025, 4096):
        for seed in (254, 255):
            for complex_rows in (False, True):
                row = measure(seed, complex_rows, 40, count=count, trials=3)
                print(json.dumps(dict(count=count, **row), allow_nan=False), flush=True)
    for complex_rows in (False, True):
        for queries in (9, 576, 1537):
            print(
                json.dumps(direct(complex_rows, queries), allow_nan=False), flush=True
            )
