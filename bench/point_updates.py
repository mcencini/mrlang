"""One acquisition and successive edits (#257). Compare fresh processes with
and without --rebuild, including one-shot cost and the all-miss path.
"""

import argparse
import json
import pathlib
import statistics
import sys
import time
from contextlib import nullcontext
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _nufft, _origin, _runtime

_tests = str(pathlib.Path(__file__).parents[1] / "src" / "tests")
sys.path.insert(0, _tests)
try:
    from card_memory import peak
finally:
    sys.path.remove(_tests)


def resident():
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024


@torch.no_grad()
def run(args):
    card = args.device == "cuda"
    g = torch.Generator().manual_seed(257)
    shape = (args.size, args.size + 16)
    samples = args.samples

    def rand(*n, dtype=torch.float32):
        return torch.randn(*n, generator=g, dtype=dtype).to(args.device)

    if args.temporal:
        mask = rand(17, *shape)
        basis = rand(6, 17, dtype=torch.complex64)
        maps = rand(args.coils, *shape, dtype=torch.complex64)
        x = rand(6, *shape, dtype=torch.complex64)
        edits = ("warm", "mask", "map", "basis")
    else:
        t = rand(samples, 3)[:, :2]
        t.mul_(args.size / 8).clamp_(-args.size / 2, args.size / 2)
        if args.contiguous:
            t = t.contiguous()
        w = rand(samples).abs_()
        maps = rand(args.coils, *shape, dtype=torch.complex64)
        x = rand(*shape, dtype=torch.complex64)
        edits = ("warm", "weight", "map", "trajectory")

    def sync():
        if card:
            torch.cuda.synchronize()

    def make():
        if args.temporal:
            encoding = mr.Sense(maps, mask=mask, basis=basis)
            return encoding if args.parent else encoding.N
        return mr.Sense(maps, traj=t, weights=w, toeplitz=False)

    def change(kind):
        if kind == "map":
            maps[0].neg_()
        elif kind == "mask":
            mask[::2].mul_(0.999)
        elif kind == "basis":
            basis[::2].neg_()
        elif kind == "weight":
            w[::2].neg_()
        elif kind == "trajectory":
            t[::2, 0].neg_()

    def elapsed(f):
        sync()
        start = time.perf_counter_ns()
        value = f()
        sync()
        return value, (time.perf_counter_ns() - start) * 1e-6

    def call(op):
        return op.N(x) if args.parent else op(x)

    def first():
        op = make()
        return op, call(op)

    (op, y), cold = elapsed(first)
    del y

    def update():
        op._renew()
        if args.parent:
            _ = op.N

    rows = {}
    for kind in edits:
        renew, apply = [], []
        for _ in range(args.repeat):
            change(kind)
            _, duration = elapsed(update)
            renew.append(duration)
            y, duration = elapsed(lambda: call(op))
            apply.append(duration)
            del y
        rows[kind] = dict(
            renew_ms=statistics.median(renew),
            apply_ms=statistics.median(apply),
            total_ms=statistics.median(
                [a + b for a, b in zip(renew, apply, strict=True)]
            ),
            reason=op._kept.get(
                "material_updates" if args.temporal else "point_updates", ()
            ),
        )
        if (offer := op._kept.get("idle")) is not None:
            rows[kind].update(retention=offer.status, candidate_bytes=offer.size)
        if card:

            def again(kind=kind):
                change(kind)
                return call(op)

            counted, taken = peak(again)
            rows[kind].update(
                allocator_extra_mib=counted,
                device_extra_mib=taken,
                allocator_resident_mib=torch.cuda.memory_allocated() / 2**20,
            )
        rows[kind]["process_peak_mib"] = resident()
    # Keep independent cold checks outside the peak and timing windows.
    for kind in rows:
        change(kind)
        expected = call(make())
        err = float((call(op) - expected).norm() / expected.norm())
        if not err < 3e-5:
            raise RuntimeError(f"{kind} relative L2 {err}")
        rows[kind]["relative_l2"] = err
        del expected
    return dict(
        **vars(args),
        shape=shape,
        cold_ms=cold,
        rows=rows,
        library=_runtime.identity(args.device),
        workers=torch.get_num_threads(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--samples", type=int, default=65536)
    p.add_argument("--coils", type=int, default=2)
    p.add_argument("--repeat", type=int, default=11)
    p.add_argument("--budget")
    p.add_argument("--contiguous", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument(
        "--temporal",
        action="store_true",
        help="Cartesian normal, 6 coefficients in 17 frames",
    )
    p.add_argument(
        "--parent",
        action="store_true",
        help="retain the temporal encoding instead of its normal",
    )
    args = p.parse_args()
    if args.parent:
        args.temporal = True
    default = (
        patch.object(_nufft, "reuse_points", lambda *a: ())
        if args.rebuild
        else nullcontext()
    )
    if args.temporal and args.rebuild:
        default = patch.object(
            _origin,
            "materialize",
            lambda key, inputs, build, wrap, visits: wrap(build()),
        )
    with default, mr.memory(budget=args.budget):
        print(json.dumps(run(args), indent=2, allow_nan=False))
