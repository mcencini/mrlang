"""Measure live CPU tensor storage during compact map setup."""

import json
from statistics import median
from time import perf_counter_ns

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from bench.cg_map_formats import Packed, layout
from bench.cg_refinement import inputs


class Live(TorchDispatchMode):
    """Track unique live storage at PyTorch operation boundaries."""

    def __init__(self, *tensors):
        super().__init__()
        self.storage = {}
        self.peak = 0
        self.observe(tensors)

    def observe(self, outputs):
        self.storage = {r: n for r, n in self.storage.items() if not r.expired()}
        for x in outputs:
            if isinstance(x, torch.Tensor):
                s = x.untyped_storage()
                self.storage[StorageWeakRef(s)] = s.nbytes()
        self.peak = max(self.peak, sum(self.storage.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.observe(out if isinstance(out, tuple | list) else (out,))
        return out


def measure(n, seed):
    maps, mask, _ = inputs(seed, 0.5, n)
    budget = sum(layout(maps.shape, "byte16x16", reuse=True))

    def build(tile):
        op = Packed(maps, mask, "byte16x16", budget, reuse=True, tile=tile)
        return op, op.metadata(maps)

    ref, base = build(None)
    tiles = [None, 2048, 8192]
    times = {tile: [] for tile in tiles}
    for i in range(3):
        for tile in tiles[i:] + tiles[:i]:
            start = perf_counter_ns()
            op, meta = build(tile)
            times[tile].append((perf_counter_ns() - start) / 1e6)
            if (
                not all(
                    torch.equal(x, y)
                    for x, y in (
                        (op.codes, ref.codes),
                        (op.scales, ref.scales),
                        (op.unit, ref.unit),
                        (meta[0], base[0]),
                    )
                )
                or meta[1:] != base[1:]
            ):
                raise AssertionError("packing changed representation")
            del op, meta
    for tile in tiles:
        with Live(maps, mask) as tracker:
            op, meta = build(tile)
        yield dict(
            n=n,
            seed=seed,
            tile=tile,
            peak=tracker.peak,
            source=maps.nbytes + mask.nbytes,
            payload=budget,
            ms=times[tile],
            median_ms=median(times[tile]),
        )
        del op, meta


def main():
    torch.set_num_threads(1)
    for n in (64, 128, 256):
        for seed in (254, 255):
            for row in measure(n, seed):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
