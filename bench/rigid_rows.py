"""#422. Force both rigid-motion implementations on an idle process.

    MRLANG_JIT=0 python -m bench.rigid_rows --device cuda --shape 128 160 192

Run separately in the unchanged and candidate installations. This is a fixed
diagnostic independent of the scheduling campaigns. CPU checks the general
passes against double-precision tensor operations. CUDA also requires the
specialized kernels and reports their timings side by side.
"""

import argparse
import json
import statistics
import time

import torch

from mrlang import _rigid as rigid
from mrlang import _runtime


@torch.no_grad()
def measure(shape, device, repeats):
    if _runtime.jit_enabled():
        raise RuntimeError("run against installed artifacts with MRLANG_JIT=0")
    card = device.type == "cuda"
    rotation = rigid._turning(torch.tensor([0.05, 0.02, -0.1], dtype=torch.float64))
    shift = torch.tensor([1.2, -0.7, 2.0], dtype=torch.float64)
    numbers = rigid.shear_passes(rotation, shift, shape, (3.0, 1.0, 2.0))
    poses = (numbers, rigid._backwards(numbers))
    there = tuple(x.to(device) for x in poses)
    gen = torch.Generator().manual_seed(422)
    source = [
        torch.randn(shape, dtype=torch.complex64, generator=gen) for _ in range(2)
    ]
    rates = torch.linspace(-0.02, 0.03, 15, dtype=torch.float64).reshape(5, 3)
    methods = ["passes", "specialized"] if card else ["passes"]

    def one(method, mode, inputs, reference):
        what = getattr(rigid, mode)
        pair = what in (rigid.TANGENT, rigid.GRADIENT)
        work = [x.to(device, copy=True) for x in inputs]
        by = rates.to(device, copy=True)
        run = rigid._turned if method == "specialized" else rigid._by_passes
        back = what in (rigid.ADJOINT, rigid.GRADIENT)
        pose = (there if method == "specialized" else poses)[back]
        if card:
            torch.cuda.synchronize(device)
            held = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        if not run(pose, shape, what, work, by=by if pair else None):
            raise RuntimeError(f"unavailable {method} {mode}, check the line library")
        if card:
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - start) * 1e3
        extra = torch.cuda.max_memory_allocated(device) - held if card else None
        if what == rigid.GRADIENT:
            work.append(by)
        errors = [
            float((x.cpu() - y).norm() / y.norm().clamp_min(1e-30))
            for x, y in zip(work, reference, strict=True)
        ]
        if not all(error < 2e-6 for error in errors):
            raise ValueError(f"{mode} {method} relative L2 errors {errors}")
        return ms, extra, max(errors)

    rows = []
    for mode in ("FORWARD", "ADJOINT", "TANGENT", "GRADIENT"):
        what = getattr(rigid, mode)
        pair = what in (rigid.TANGENT, rigid.GRADIENT)
        inputs = source[: 1 + pair]
        reference = [x.cdouble() for x in inputs]
        by = rates.clone()
        back = what in (rigid.ADJOINT, rigid.GRADIENT)
        rigid._stepped(poses[back], what, reference, by=by)
        if what == rigid.GRADIENT:
            reference.append(by)

        for name in methods:
            one(name, mode, inputs, reference)
        samples = {name: [] for name in methods}
        for i in range(repeats):
            for name in methods[:: -1 if i % 2 else 1]:
                samples[name].append(one(name, mode, inputs, reference))
        for name, result in samples.items():
            ms, peak, error = zip(*result, strict=True)
            rows.append(
                dict(
                    mode=mode,
                    method=name,
                    median_ms=statistics.median(ms),
                    max_relative_l2=max(error),
                    torch_extra_bytes=max(peak) if card else None,
                )
            )
    return dict(shape=shape, libraries=_runtime.identity(device.type), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shape", nargs=3, type=int, default=(12, 24, 36))
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.shape) < 1:
        parser.error("positive shape and repeats required")
    print(
        json.dumps(
            measure(tuple(args.shape), torch.device(args.device), args.repeats),
            indent=2,
        )
    )
