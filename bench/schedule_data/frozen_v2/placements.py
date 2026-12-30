"""Does the time of a way depend on where a call's arrays lie, and does its trial see it?

    placements.py OUT.jsonl IDS --manifest dev.json [--device cpu] [--starts 2]

For each row and start, in a process of its own with cold wisdom:
1. the first call with its trial, as a user has it, and what the trial read;
2. every way of that trial, forced on copies of one operator (same maps, same image), in
   turns in 10 placements of what a call allocates itself: before each, scratch and cache are
   given back and a pad of another size is held, so that output and scratch land elsewhere.
   Milliseconds: mean of queued and waited calls, as in the trial, and waited calls alone.
Goes beside turns.py and runner.py (bench/schedule_data/frozen_v2)."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

PADS = (0, 6, 34, 90, 130, 270, 14, 62, 182, 398)  # MiB


def row(args) -> dict:
    import torch

    import runner
    from mrlang import _choices, _composed

    card = args.device == "cuda"
    device = torch.device("cuda", 0) if card else torch.device("cpu")
    made = runner.Row(dict(about={}), args.device)
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    torch.set_num_threads(1)
    case = runner.as_shots_are(cases.make(manifest, args.ids, runner.Once(made.dev)))
    op, x = case["op"], case["x"]
    twins = {}
    op(x)
    told = _composed.told(op, device)
    trial = told.get("trial_ms") or {}
    for n in trial:
        form = n.replace(": ", " / ", 1) if ": " in n else f"given / {n}"
        twins[n] = made._forced(op, "K" if n == "kernels" else form)
    for run in twins.values():
        run(x)
    ms = {n: [] for n in twins}
    waited = {n: [] for n in twins}
    for mib in PADS:
        _choices._give_back(device)
        pad = torch.empty(mib << 20, dtype=torch.uint8, device=device) if mib else None
        order = list(twins)
        k = PADS.index(mib) % len(order)
        for n in order[k:] + order[:k]:

            def run(n=n):
                return twins[n](x)

            ms[n].append(1e3 * _choices._best(run, device, least=5e-3, times=1, alone=True))
            some = []
            for _ in range(9):
                if card:
                    torch.cuda.synchronize()
                t = time.perf_counter()
                y = run()
                if card:
                    torch.cuda.synchronize()
                some.append(1e3 * (time.perf_counter() - t))
                del y
            waited[n].append(median(some))
            _choices._give_back(device)
        del pad
    return dict(id=args.ids, selected=told["selected"], trial=trial, ms=ms, waited=waited)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--starts", type=int, default=2)
    p.add_argument("--one", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.one:
        with args.out.open("a") as f:
            f.write(json.dumps(row(args)) + "\n")
        return
    for one in args.ids.split(",") * args.starts:
        ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), one, "--one"]
        ask += ["--manifest", str(args.manifest), "--device", args.device]
        with tempfile.TemporaryDirectory() as cold:
            env = os.environ | {"MRLANG_WISDOM": str(Path(cold) / "wisdom")}
            if subprocess.run(ask, env=env).returncode:
                print(one, "FAILED")
                continue
        r = json.loads(args.out.read_text().splitlines()[-1])
        print(one, "took", r["selected"])
        for n, v in r["ms"].items():
            w = r["waited"][n]
            print(f"  trial {r['trial'][n]:.3f}  placements " + " ".join(f"{t:.3f}" for t in v)
                  + f"  waited {min(w):.3f} to {max(w):.3f}  {n}")


if __name__ == "__main__":
    main()
