"""Fixed and adaptive FP32 rescoring of the compact three-byte CPU table."""

import json
import tempfile
from unittest.mock import patch

import torch

from bench.dictionary_adaptive import bounds
from bench.dictionary_half import relative
from bench.dictionary_rescore import split
from bench.dictionary_three import Three, reference
from bench.dictionary_tiles import signals
from bench.dictionary_timed import build, match


def measure(f, family, atoms, x, batch=32):
    import mrlang as mr

    d = mr.Dictionary(atoms)
    ref = d.match(x)
    proj = d.project(x.clone())
    packed = Three(atoms, atoms.nbytes)
    decoded = mr.Dictionary(reference(atoms))
    limits = bounds(d._unit, decoded._unit)
    table = packed.rows, packed.norm, split(d._unit), limits
    components = 32 * (1 + atoms.is_complex())
    for fixed, cap in [(True, k) for k in (1, 2, 4, 8, 16, 63)] + [(False, 16)]:
        index, scale, width, *_ = match(f, d, table, x, cap, batch, fixed=fixed)
        if cap == 1 and not torch.equal(index, decoded.match(x).index):
            raise AssertionError("packed winner changed")
        misses = index != ref.index
        if not fixed and misses.any():
            raise AssertionError("adaptive miss")
        y = torch.empty_like(x)
        d._onto(x, 0, y, place=index.float())
        if not torch.equal(y[:, ~misses], proj[:, ~misses]):
            raise AssertionError("projection changed for a recovered label")
        torch.testing.assert_close(
            scale[~misses], ref.scale[~misses], rtol=2e-6, atol=2e-6
        )
        fallback = width == 0
        yield dict(
            family=family,
            complex=x.is_complex(),
            fixed=fixed,
            cap=cap,
            batch=batch,
            signals=x.shape[1],
            misses=int(misses.sum()),
            fallback=int(fallback.sum()),
            rescored=int(width.masked_fill(fallback, cap).sum()),
            projection_error=relative(y, proj),
            scale_error=relative(scale, ref.scale),
            table_bytes=packed.rows.nbytes + packed.norm.nbytes,
            unit_bytes=table[2].nbytes,
            scratch_bytes=batch * (8 * (cap + 1) + 4 * components + 8)
            + 64 * (components + 1) * 4,
        )


def main():
    from mrlang import _equation
    from test_dictionary import image

    torch.set_num_threads(1)
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(_equation.Nearest, "whole", 1),
    ):
        f = build(folder)
        for dtype in (torch.float32, torch.complex64):
            for args in signals(dtype):
                for record in measure(f, *args):
                    print(json.dumps(record, allow_nan=False), flush=True)
            g = torch.Generator().manual_seed(254)
            rows = torch.randn(16384, 32, dtype=dtype, generator=g)
            atoms = rows[:256].repeat_interleave(64, 0) + 1e-4 * rows
            x = image(atoms, (256,), dtype, noise=0)[0]
            for record in measure(f, "wide", atoms, x):
                print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
