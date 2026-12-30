"""What happens in one waited call of a way, event by event (issue 412).

    one_call.py OUT.txt [IDS] --manifest dev.json [--device cpu]

The kernels and the best way of rows of turns.py, forced, as public calls on the same
arrays: the time until ``run(x)`` is back, and until the card is done, medians of 200;
what the call kept ("ready" and its type: one step of C++, or not); then one warm call
under torch.profiler with every event of the driver and the card, in order."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from turns import BEST


def one(args) -> None:
    import torch
    from torch.profiler import ProfilerActivity, profile

    import runner

    card = args.device == "cuda"
    sync = torch.cuda.synchronize if card else lambda: None
    made = runner.Row(dict(about={}), args.device)
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    torch.set_num_threads(1)
    case = runner.as_shots_are(cases.make(manifest, args.ids, runner.Once(made.dev)))
    op, x = case["op"], case["x"]
    asks = [ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * card
    with args.out.open("a") as f:

        def say(*what):
            print(*what, file=f)

        for name in ("K", args.way or BEST[args.ids]):
            run = made._forced(op, name)
            for _ in range(20):
                run(x)
            back, done = [], []
            for _ in range(200):
                sync()
                t = time.perf_counter_ns()
                y = run(x)
                back.append(time.perf_counter_ns() - t)
                sync()
                done.append(time.perf_counter_ns() - t)
                del y
            say(f"\n== {args.ids}  {'kernels' if name == 'K' else name}")
            say(f"back after {median(back) / 1e3:.1f} us, done after "
                f"{median(done) / 1e3:.1f} us (medians of 200, no profiler)")
            kept = {str(k): type(v).__module__ + "." + type(v).__qualname__
                    for k, v in run._kept.items()}
            say(f"ready: {kept.get('ready', 'not there')}; all that is kept: {kept}")
            for turn in range(2):  # the first pays for the profiler's own start
                with profile(activities=asks) as p:
                    for _ in range(5):
                        run(x)
                        sync()
                    sync()
                    time.sleep(0.002)
                    with torch.profiler.record_function("THE CALL"):
                        y = run(x)
                        with torch.profiler.record_function("THE WAIT"):
                            sync()
                    del y
            events = sorted(p.profiler.kineto_results.events(), key=lambda e: e.start_ns())
            call = next(e for e in events if e.name() == "THE CALL")
            t0, end = call.start_ns(), call.start_ns() + call.duration_ns()
            say(f"{'start us':>9} {'takes us':>9} {'gap us':>8}  where  event   "
                "(gap: on the card, since the end of the event before)")
            before = None
            for e in events:
                s, d = e.start_ns(), e.duration_ns()
                if not t0 <= s <= end or e is call:
                    continue
                on = "CPU" not in str(e.device_type())
                gap = ""
                if on:
                    gap = "" if before is None else f"{(s - before) / 1e3:.1f}"
                    before = s + d
                say(f"{(s - t0) / 1e3:9.1f} {d / 1e3:9.1f} {gap:>8}  "
                    f"{'CARD' if on else 'cpu':5}  {e.name()[:110]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="?", default="c01-52,c00-39")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--way")
    p.add_argument("--one", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.one:
        return one(args)
    for i in args.ids.split(","):
        ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), i, "--one"]
        ask += ["--manifest", str(args.manifest), "--device", args.device]
        ask += ["--way", args.way] if args.way else []
        if subprocess.run(ask).returncode:
            print(i, "FAILED")


if __name__ == "__main__":
    main()
