"""Cut the single-plane adjoint before or after its short FFT.

Run one route per process for peak RSS. Use 'paired' for interleaved timing.
"""

import argparse
import json
import os
import time

from bench import schedule_cpu_routes as routes
from bench import schedule_layout as layout

CUTS = ("whole", "before", "after", "both")


def _stages(plans, cut):
    from mrlang._linop import _Compose

    sample, fft, tail = (plans[key] for key in ("sample", "fft", "expand_sum"))
    if cut == "whole":
        return [plans["whole"]]
    if cut == "before":
        return [sample, _Compose([*tail._factors(), fft], simple=True)]
    if cut == "after":
        return [_Compose([fft, sample], simple=True), tail]
    if cut == "both":
        return [sample, fft, tail]
    raise ValueError(cut)


def _prepare(plans, cut, x):
    import torch
    from mrlang import _runtime

    runs, outputs, stages = [], [], []
    for op in _stages(plans, cut):
        out = torch.full(op.oshape, float("nan"), dtype=x.dtype)
        info = {}
        runs.append(routes._bind("passes", op, x, out, info))
        outputs.append(out)
        stages.append(info)
        x = out
    result = dict(
        stages=stages,
        samples_ms=[],
        grid_bytes=sum(t.nbytes for t in outputs[:-1]),
        max_work_bytes=max(s["work"] for s in stages) * x.element_size(),
    )

    def invoke():
        before = dict(_runtime.LINE_CALLS)
        start = time.perf_counter_ns()
        for run in runs:
            run()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        calls = _runtime.LINE_CALLS
        if (
            calls["fused"] - before["fused"] != sum(s["counted_passes"] for s in stages)
            or calls["plain"] != before["plain"]
        ):
            raise RuntimeError("unexpected native call counts")
        return elapsed

    return result, invoke, outputs[-1]


def _order(cuts, i, counterbalance):
    cycle, start = divmod(i, len(cuts))
    order = cuts[start:] + cuts[:start]
    return order[::-1] if counterbalance and cycle % 2 else order


def measure(n, mode, repeat, *, threads=1, counterbalance=False):
    import torch
    from mrlang import _runtime

    attached = _runtime.threads_attached()
    if (
        _runtime.jit_enabled()
        or torch.get_num_threads() != threads
        or (threads > 1 and not attached)
    ):
        raise RuntimeError("requires AOT and the requested CPU thread pool")
    cuts = CUTS if mode == "paired" else (mode,)
    mask = routes._mask("explicit", (n, n), 2)
    g = torch.Generator().manual_seed(404)
    maps, x = torch.randn(2, 8, n, n, generator=g, dtype=torch.complex64)
    plans = layout._plans(maps, mask, 1)
    report = dict(
        size=n,
        mode=mode,
        library=_runtime.identity("cpu"),
        threads=threads,
        threads_attached=attached,
        counterbalance=counterbalance,
        peak_before_bind_bytes=routes._peak_bytes(),
        cuts={},
    )
    runs, outputs = {}, {}
    for cut in cuts:
        report["cuts"][cut], runs[cut], outputs[cut] = _prepare(plans, cut, x)
        runs[cut]()
    for i in range(repeat):
        order = _order(cuts, i, counterbalance)
        for cut in order:
            report["cuts"][cut]["samples_ms"].append(runs[cut]())
    report["peak_through_run_bytes"] = routes._peak_bytes()
    ref = routes._reference("adjoint", maps, mask, x)
    for cut, out in outputs.items():
        error = float((out - ref).norm() / ref.norm())
        layout._check(error)
        report["cuts"][cut]["relative_error"] = error
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=[192, 256, 384, 512])
    parser.add_argument("mode", choices=(*CUTS, "paired"))
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--counterbalance",
        action="store_true",
        help="reverse every second cycle of rotations",
    )
    args = parser.parse_args()
    if min(args.repeat, args.threads) < 1:
        parser.error("repeat and threads must be positive")
    os.environ.update(routes._environment("passes", args.threads))
    print(
        json.dumps(
            measure(
                args.size,
                args.mode,
                args.repeat,
                threads=args.threads,
                counterbalance=args.counterbalance,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
