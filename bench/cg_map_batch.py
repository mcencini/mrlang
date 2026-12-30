"""Reuse compact SENSE maps over bounded groups of original right-hand sides."""

import json
from time import perf_counter_ns

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from bench.cg_map_choice import prepared_trial
from bench.cg_map_correction import TARGET, solve
from bench.cg_map_formats import Packed
from bench.cg_map_probe import isotropic
from bench.cg_refinement import inputs, problem


def signals(seed, rate):
    data = inputs(seed, rate)[2]
    gen = torch.Generator().manual_seed(seed + 10000)
    return [data] + [
        torch.randn(data.shape, dtype=data.dtype, generator=gen) for _ in range(3)
    ]


def full_solve(op, data, shift):
    x, trace = solve(op, op.H(data), shift, TARGET)
    return x, dict(
        bound=trace[-1]["bound"], products=trace[-1]["products"], storage="fp32"
    )


def compact_group(seed, rate, shift, data, live):
    import mrlang as mr

    maps, mask = inputs(seed, rate)[:2]
    source = StorageWeakRef(maps.untyped_storage())
    op = Packed(maps, mask, "byte16x16", 4516, reuse=True)
    meta = op.metadata(maps)
    live.extend(
        StorageWeakRef(t.untyped_storage())
        for t in (op.codes, op.scales, op.unit, meta[0])
    )
    estimate = isotropic(meta, mask, shift)
    if estimate is None or estimate > TARGET:
        return None
    original = mr.Sense(maps, mask=mask, storage=torch.complex64)
    rhs = [original.H(y) for y in data]
    if sum(b.untyped_storage().nbytes() for b in rhs) != len(data) * 2048:
        raise AssertionError("unexpected RHS storage")
    live.extend(StorageWeakRef(b.untyped_storage()) for b in rhs)
    del original, maps
    if not source.expired():
        raise AssertionError("original maps still live")
    out = []
    for b, y in zip(rhs, data, strict=True):
        x, row = prepared_trial(op, b, "byte16x16", shift, meta, mask, y, TARGET)
        value = row.get("bound")
        if value is None or not 0 <= value <= TARGET:
            x = None
        out.append(
            (x, dict(storage="byte16x16", bound=value, products=row["products"]))
        )
    return out


@torch.no_grad()
def dispatch(seed, rate, shift, data, width):
    import mrlang as mr

    if width not in (0, 1, 2, 4):
        raise ValueError("invalid group width")
    out = []
    packs = 0
    if width:
        for i in range(0, len(data), width):
            live = []
            group = compact_group(seed, rate, shift, data[i : i + width], live)
            packs += 1
            if not all(token.expired() for token in live):
                raise AssertionError("group retained across attempts")
            if group is None:
                break
            out.extend(group)
    # Stream FP32 only after compact maps and original RHS queues expire.
    out.extend([(None, dict(products=0))] * (len(data) - len(out)))
    if any(x is None for x, _ in out):
        maps, mask = inputs(seed, rate)[:2]
        full = mr.Sense(maps, mask=mask, storage=torch.complex64)
        for i, (x, row) in enumerate(out):
            if x is None:
                image, info = full_solve(full, data[i], shift)
                info["products"] += row["products"]
                out[i] = (image, info)
    return out, packs


def compare(seed, rate, shift, index):
    data = signals(seed, rate)
    widths = [0, 1, 2, 4]
    runs = {}
    for width in widths[index:] + widths[:index]:
        start = perf_counter_ns()
        out, packs = dispatch(seed, rate, shift, data, width)
        runs[width] = (out, packs, (perf_counter_ns() - start) / 1e6)
    _, _, _, gram, _ = problem(seed, rate)
    import mrlang as mr

    maps, mask = inputs(seed, rate)[:2]
    full = mr.Sense(maps, mask=mask, storage=torch.complex64)
    matrix = gram + shift * torch.eye(len(gram), dtype=gram.dtype)
    rhs = torch.stack([full.H(y).flatten().cdouble() for y in data], dim=1)
    refs = torch.linalg.solve(matrix, rhs).T
    for width, (out, packs, ms) in runs.items():
        results = []
        for i, (x, row) in enumerate(out):
            if x is None:
                raise AssertionError("unverified output")
            err = float((x.flatten().cdouble() - refs[i]).norm() / refs[i].norm())
            if not err <= row["bound"] <= TARGET:
                raise AssertionError("invalid bound")
            if width and (
                not torch.equal(x, runs[1][0][i][0]) or row != runs[1][0][i][1]
            ):
                raise AssertionError("reuse changed output")
            results.append(dict(**row, error=err))
        yield dict(
            seed=seed,
            rate=rate,
            shift=shift,
            width=width,
            packs=packs,
            ms=ms,
            results=results,
        )


def main():
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    torch.set_num_threads(1)
    list(compare(254, 0.5, 0.04, 0))
    index = 0
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.005, 0.01, 0.04):
                for record in compare(seed, rate, shift, index % 4):
                    print(json.dumps(record, allow_nan=False), flush=True)
                index += 1


if __name__ == "__main__":
    main()
