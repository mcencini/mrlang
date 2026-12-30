"""Fresh CPU development check of the unchanged #792 traversal rule."""

import argparse
import json
import math
import os

from bench.schedule_named import library, measure

GRIDS = ((6, 18, 20), (12, 20, 30), (32, 36, 40), (40, 54, 60))


def cases():
    # The IDs label deterministic shapes, not generated products.
    key = 79200
    for grid in GRIDS:
        for axis in range(3):
            for batch in ((4,), (2, 2), (3,)):
                yield key, (*batch, *grid), axis
                key += 1


def product(shape, axis):
    import test_composed as ref
    import torch

    dim = len(shape) - 3 + axis
    # Distinct phases on the last batch axis stop all parts sharing
    # one ramp. For (2, 2) the two outer groups reuse the same pair.
    numbers = torch.arange(3 * shape[-4], dtype=torch.float64).reshape(-1, 3)
    fft = ref.FFT(shape, (dim,), centered=False)
    ramp = ref.Ramp(shape, 0.035 * numbers + 0.05, dim)
    factors = [fft, ramp, fft.H]
    t = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    x = torch.complex(torch.sin(t * 0.37), torch.cos(t * 0.59))
    want = x.cdouble()
    for factor in factors:
        want = ref.applied(factor, want)
    return ref._Compose(factors[::-1], simple=True), x, x.roll(2, dims=-1), want


def capture(path, repeat):
    import torch

    torch.set_num_threads(4)
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != [0, 1, 2, 3]:
        raise RuntimeError("run pinned to CPUs 0-3")
    with library(path) as context:
        for key, shape, axis in list(cases())[:: -1 if repeat else 1]:
            case = dict(
                context,
                affinity=affinity,
                seed=key,
                input=list(shape),
                output=list(shape),
                order_seed=key + 1000 * repeat,
            )
            row = measure(
                *product(shape, axis), case, 11, case["order_seed"], automatic=True
            )
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True)
    p.add_argument("--repeat", type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    capture(args.library, args.repeat)
