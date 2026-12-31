"""Measure the 2x2 plane adjoint with independent planes interleaved last.

Run each width in a fresh process. Only explicitly composed CPU passes run.
The sampling tables and short FFT axes come from a genuine 2D lowering.
"""

import argparse
import json
import math
import os
import time

from bench import schedule_cpu_routes as routes


def _check(error):
    if not math.isfinite(error) or error > 1e-4:
        raise ArithmeticError(f"plane adjoint relative error {error}")


def _plans(maps, mask, width):
    import mrlang as mr
    from mrlang import _lattice
    from mrlang._linop import _Compose

    op = mr.Sense(maps if width == 1 else maps[..., 0].contiguous(), mask=mask).H
    short = _lattice.stand_in(op, maps.device)
    routes._check_folds(_lattice, short, 4, {})
    coils, up, fft, down = short._factors()
    if not (
        isinstance(coils.op, mr.Coils)
        and isinstance(up.op, _lattice.Fold)
        and isinstance(fft.op, mr.FFT)
        and fft.op.axes == (1, 2)
        and not fft.op.centered
        and isinstance(down, _lattice.Fold)
        and up.op.axis == down.axis == 1
    ):
        raise RuntimeError("unexpected lowering of plane adjoint")

    def extend(f):
        return _lattice.Fold(f.onto, f.phases, f.oshape[1:], (*f.ishape, width), f.axis)

    if width > 1:
        down = extend(down)
        up = extend(up.op).H
        fft = mr.FFT(down.oshape, fft.op.axes, centred=False).H
        coils = mr.Coils(maps, maps.shape[1:]).H

    return {
        "whole": _Compose([coils, up, fft, down], simple=True),
        "sample": down,
        "fft": fft,
        "expand_sum": _Compose([coils, up], simple=True),
    }


def measure(n, width, repeat, *, chain=False):
    import torch
    from mrlang import _runtime

    if _runtime.jit_enabled() or torch.get_num_threads() != 1:
        raise RuntimeError("requires AOT and one CPU worker")
    mask = routes._mask("explicit", (n, n), 2)
    # The first w planes are identical across widths.
    g = torch.Generator().manual_seed(404)
    pairs = torch.randn(width, 2, 8, n, n, generator=g, dtype=torch.complex64)
    original, data = (t.contiguous() for t in pairs.unbind(1))
    del pairs
    maps, x = (
        t[0] if width == 1 else t.movedim(0, -1).contiguous() for t in (original, data)
    )
    plans = _plans(maps, mask, width)
    record = dict(
        size=n,
        width=width,
        threads=1,
        fft_library=_runtime.fft_library(),
        cpu_level=_runtime.cpu_level(),
        torch_version=torch.__version__,
        library=_runtime.identity("cpu"),
        stages={},
    )
    runs, outputs = {}, {}
    current = x
    for name, op in plans.items():
        out = torch.full(op.oshape, float("nan"), dtype=x.dtype)
        info = dict(samples_ms=[])
        runs[name] = routes._bind("passes", op, current, out, info)
        record["stages"][name] = info
        outputs[name] = out
        if name != "whole":
            current = out

    def invoke(name):
        before = dict(_runtime.LINE_CALLS)
        start = time.perf_counter_ns()
        got = runs[name]()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        info = record["stages"][name]
        routes._check_calls(
            "passes",
            before,
            _runtime.LINE_CALLS,
            counted_passes=info["counted_passes"],
        )
        if got.data_ptr() != outputs[name].data_ptr():
            raise RuntimeError("native output buffer changed")
        return elapsed

    # Materialize each stage once. Thereafter its input stays identical.
    for name in runs:
        invoke(name)
    if chain:
        record["chain_ms"] = []
    order = ("whole", "chain") if chain else tuple(runs)
    for i in range(repeat):
        for name in reversed(order) if i % 2 else order:
            if name == "chain":
                start = time.perf_counter_ns()
                for step in ("sample", "fft", "expand_sum"):
                    invoke(step)
                record["chain_ms"].append((time.perf_counter_ns() - start) / 1e6)
            else:
                record["stages"][name]["samples_ms"].append(invoke(name))
    record["peak_through_run_bytes"] = routes._peak_bytes()
    for name in ("whole", "expand_sum"):
        got = outputs[name]
        errors = []
        for j in range(width):
            ref = routes._reference("adjoint", original[j], mask, data[j])
            plane = got if width == 1 else got[..., j]
            error = float((plane - ref).norm() / ref.norm())
            _check(error)
            errors.append(error)
        record["stages"][name]["max_plane_error"] = max(errors)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=[256, 512])
    parser.add_argument("width", type=int, choices=[1, 7, 8])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--chain", action="store_true", help="time the three stages together"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    os.environ.update(routes._environment("passes", 1))
    print(
        json.dumps(
            measure(args.size, args.width, args.repeat, chain=args.chain),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
