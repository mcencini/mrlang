"""Warm projection controls for the FP16 CPU dictionary."""

import json
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_reconstruction import fixture


class Decoded(CompactDictionary):
    """Diagnostic upper storage control, keeping all decoded rows."""

    def __init__(self, atoms):
        super().__init__(atoms)
        self.wide = super()._decode(slice(None))

    def _decode(self, where):
        return self.wide[where]


@torch.no_grad()
def measure(complex_rows):
    op, data, atoms, _, _, _ = fixture(254, complex_rows, 40)
    x = mr.cg(op.N, op.H(data), iters=8)
    d = CompactDictionary(atoms)
    cached = Decoded(atoms)
    small = CompactDictionary(atoms)
    small._voxels = 64
    paths = dict(native=mr.Dictionary(atoms), small=small, compact=d, cached=cached)
    result = {name: p.project(x.clone()) for name, p in paths.items()}
    for name in ("small", "cached"):
        assert torch.equal(result[name], result["compact"])
    samples = {name: [] for name in paths}
    for repeat in range(10):
        for name in reversed(paths) if repeat % 2 else paths:
            v = x.clone()
            start = perf_counter_ns()
            paths[name].project(v)
            samples[name].append((perf_counter_ns() - start) / 1e6)
    return dict(
        complex=complex_rows,
        extra_bytes=cached.wide.nbytes,
        ms=samples,
        medians={k: median(v) for k, v in samples.items()},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for complex_rows in (False, True):
        print(json.dumps(measure(complex_rows), allow_nan=False))
