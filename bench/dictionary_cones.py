"""One-worker comparison of the native CPU default and two exhaustive paths."""

import gc
import itertools
import json
import random
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench.dictionary_rescore import split
from bench.dictionary_tiles import signals
from bench.dictionary_timed import build, match, ms

PATHS = ("default", "whole", "grouped")


def orders():
    """Each ordering twice, with each method first four times."""
    seq = list(itertools.permutations(PATHS)) * 2
    random.Random(519).shuffle(seq)
    return seq


def prepare(d):
    unit = split(d._unit)
    rows = unit.view(len(unit) // 64, 64, -1).transpose(1, 2).contiguous()
    # Cap zero reads only rows in the #519 helper.
    return rows, d._over.flatten(), unit, (0.0, 0.0)


def measure(f, family, atoms, x):
    import mrlang as mr
    from mrlang import _equation, _formula

    if _equation.Nearest.whole != 0:
        raise RuntimeError("expected native default")
    first = {k: [] for k in PATHS}
    seen = {}
    samples = {k: [] for k in PATHS}
    scale_error = {k: 0.0 for k in PATHS}

    def native(d):
        got = d.match(x)
        return got.index, got.scale

    def grouped(d, table):
        return match(f, d, table, x, 0, 256)[:2]

    # Prime once before measuring fresh-dictionary costs. Native modes share
    # one dictionary in warm rounds, with a new flag sent on each call.
    shared = mr.Dictionary(atoms)
    seen["default"] = native(shared)
    with patch.object(_equation.Nearest, "whole", 1):
        seen["whole"] = native(shared)
    table = prepare(shared)
    seen["grouped"] = grouped(shared, table)

    # Inspect exactly the flag sent to the CPU task for the shared native dictionary.
    (near,) = (t for t in shared._matched._tables if isinstance(t, _equation.Nearest))
    modes = {}
    for path in ("default", "whole"):
        with patch.object(_equation.Nearest, "whole", int(path == "whole")):
            modes[path] = _formula._told(near, x.device).turns_row
    if modes != {"default": 0, "whole": 1}:
        raise AssertionError(modes)
    ref, scale = seen["whole"]

    def check(path, pair):
        ids, fit = pair
        if not torch.equal(ids, ref):
            raise AssertionError((path, family, int((ids != ref).sum())))
        torch.testing.assert_close(fit, scale, rtol=2e-6, atol=2e-6)
        scale_error[path] = max(scale_error[path], float((fit - scale).abs().max()))

    for path in PATHS:
        check(path, seen[path])
    for i in range(len(PATHS)):
        for path in PATHS[i:] + PATHS[:i]:
            gc.collect()
            with patch.object(_equation.Nearest, "whole", int(path == "whole")):
                start = perf_counter_ns()
                d = mr.Dictionary(atoms)
                if path == "grouped":
                    prepared = prepare(d)
                    pair = grouped(d, prepared)
                else:
                    pair = native(d)
                first[path].append(ms(start))
            check(path, pair)
            del d
    gc.collect()
    for turn in [PATHS, *orders()]:
        for path in turn:
            with patch.object(_equation.Nearest, "whole", int(path == "whole")):
                start = perf_counter_ns()
                pair = grouped(shared, table) if path == "grouped" else native(shared)
                elapsed = ms(start)
            check(path, pair)
            samples[path].append(elapsed)
    return dict(
        family=family,
        complex=x.is_complex(),
        atoms=len(atoms),
        k=len(x),
        voxels=x.shape[1],
        flags=modes,
        first_ms=first,
        samples_ms={k: v[1:] for k, v in samples.items()},
        max_scale_error=scale_error,
        native_bytes=near.on(x.device, False)[0].nbytes,
        grouped_bytes=table[0].nbytes,
    )


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        f = build(folder)
        for dtype in (torch.float32, torch.complex64):
            for args in signals(dtype):
                print(json.dumps(measure(f, *args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
