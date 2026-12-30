"""Whole ``ShotSense`` calls with every shot forced to one way, in placements, and one shot
of the same operator by the same ways as the trial reads it: do the two agree?

    shot_placements.py OUT.jsonl IDS --manifest dev.json [--starts 2]

For each row and start, in a process of its own with cold wisdom:
1. the first call with its trial, as a user has it, and what the trial read of one shot;
2. in 10 placements (placements.py), in turns, by the kernels and by each way of that trial:
   ``call``    the whole call, all shots forced: median of 9 waited calls, ms
   ``queued``  the same as the trial would read it, mean of queued and waited calls
   ``shot``    the first shot alone, forced, as the trial reads it (``_choices._best``)
   ``inside``  the shots inside a waited call, the card waited for around each: ms of a shot
3. the launches of each by a profiler, of a whole call and of the shot alone: us a launch.
Goes beside runner.py and placements.py."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from placements import PADS


def row(args) -> dict:
    import torch

    import runner
    from mrlang import _choices, _rigid

    device = torch.device("cuda", 0)
    made = runner.Row(dict(about={}), "cuda")
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    torch.set_num_threads(1)
    case = runner.as_shots_are(cases.make(manifest, args.ids, runner.Once(made.dev)))
    op, x = case["op"], case["x"]
    sync, clock = torch.cuda.synchronize, time.perf_counter
    shots = runner.Shots.of(op)
    op(x)
    told = shots.told()
    trial, lines, s = told["trial_ms"], shots.lines, shots.some[0]
    taken = [lines.shots[k]["taken"][shots.way, device] for k in shots.some]
    ways = shots.ways()
    # Of the encoding's own product, on which the trial ran: the same arrays.
    one = shots.asked[0]
    v = torch.randn(one.ishape, dtype=torch.complex64, device=device)
    whole, alone = {}, {}
    for n in trial:
        name = n.removeprefix("given: ")
        whole[n] = shots.hand if n == "kernels" else ways.made[name].each
        alone[n] = made._forced(one, "K" if n == "kernels" else f"given / {name}")
        shots.go(whole[n])
        op(x)
        alone[n](v)

    inside: list = []
    plain = _rigid._ShotLines._through

    def through(self, *a, **k):
        sync()
        t = clock()
        plain(self, *a, **k)
        sync()
        inside.append(1e3 * (clock() - t))

    def waited(run, count=9):
        some = []
        for _ in range(count):
            sync()
            t = clock()
            y = run()
            sync()
            some.append(1e3 * (clock() - t))
            del y
        return median(some)

    def read(run):
        return 1e3 * _choices._best(run, device, least=5e-3, times=1, alone=True)

    out = {k: {n: [] for n in trial} for k in ("call", "queued", "shot", "inside", "out_at")}
    for k, mib in enumerate(PADS):
        _choices._give_back(device)
        pad = torch.empty(mib << 20, dtype=torch.uint8, device=device) if mib else None
        order = list(trial)
        for n in order[k % len(order) :] + order[: k % len(order)]:
            shots.go(whole[n])
            out["queued"][n].append(read(lambda: op(x)))
            out["call"][n].append(waited(lambda: op(x)))
            y = op(x)
            out["out_at"][n].append(y.data_ptr())
            del y
            inside.clear()
            _rigid._ShotLines._through = through
            for _ in range(5):
                op(x)
            _rigid._ShotLines._through = plain
            out["inside"][n].append(median(inside))
            _choices._give_back(device)
            out["shot"][n].append(read(lambda n=n: alone[n](v)))
            _choices._give_back(device)
        del pad
    launches = {}
    for n in trial:
        shots.go(whole[n])
        launches[n] = dict(call=made.st._ran(op, x), shot=made.st._ran(alone[n], v))
    passes = [w is not None for w in taken]
    return dict(id=args.ids, selected=told["selected"], shots=len(shots.some), by_passes=passes,
                trial=trial, **out, launches=launches)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--starts", type=int, default=2)
    p.add_argument("--one", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.one:
        with args.out.open("a") as f:
            f.write(json.dumps(row(args)) + "\n")
        return
    for one in args.ids.split(",") * args.starts:
        ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), one, "--one"]
        ask += ["--manifest", str(args.manifest)]
        with tempfile.TemporaryDirectory() as cold:
            env = os.environ | {"MRLANG_WISDOM": str(Path(cold) / "wisdom")}
            if subprocess.run(ask, env=env).returncode:
                print(one, "FAILED")
                continue
        r = json.loads(args.out.read_text().splitlines()[-1])
        print(one, "took", r["selected"], "shots", r["shots"], "by passes", r["by_passes"])
        for n, read in r["trial"].items():
            print(f" {n}\n  trial {read:.3f}")
            for k in ("call", "queued", "shot", "inside"):
                v = r[k][n]
                print(f"  {k:7}" + " ".join(f"{t:.3f}" for t in v) + f"  median {median(v):.3f}")
            for k, some in r["launches"][n].items():
                us = [round(q["us"]) for q in some or []]
                print(f"  launches of the {k}: {len(us)}, {sum(us) / 1e3:.3f} ms: {us}")


if __name__ == "__main__":
    main()
