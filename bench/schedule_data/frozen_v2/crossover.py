"""Whether the place of the maps on the card moves a pass, or the call around it (412).

    crossover.py OUT.jsonl --manifest dev.json [--reversed] [--device cpu] [IDS]

One plan, ``launches 1``, through two encodings a and b of equal tensors in two places,
each by its name and as an ordinary call that ``_composed.force`` made go that way, and as
a control an operator more on the tensors of a.  One input, 40 rounds in random order, a
process a row.  ``--reversed`` makes b first.  Addresses are those of the card."""

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

IDS = "c00-25,c00-26,x-01,x-02,c00-05,c10-25"
ROUNDS, PAGE = 40, 2 << 20


def row(args) -> dict:
    import torch
    from mrlang import _composed, _lattice

    import runner

    card = args.device == "cuda"
    dev = torch.device("cuda", 0) if card else torch.device("cpu")
    sync = torch.cuda.synchronize if card else lambda: None
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    torch.set_num_threads(1)
    made = {}
    for name in "ba" if args.reversed else "ab":
        made[name] = cases.make(manifest, args.ids, lambda t: t.to(dev, copy=True))
    x = made["a"]["x"]
    made["b"]["x"] = None

    def named(op) -> tuple:
        """The way: first one of the choice that goes image by image of a coil."""
        found = _composed._every_way(_lattice.stand_in(op, dev), dev, False)
        some = [n for n in found if n.endswith(args.way)]
        want = [n for n in some if ">" in n or "<" in n] or some
        return want[0], found[want[0]]

    runs, plans = {}, {}
    for name in ("a", "b", "a again"):
        op = made[name[0]]["op"]
        shots = runner.Shots.of(op) if name != "a again" else None
        if shots is not None:
            ways = shots.ways()
            some = [n for n in ways.made if n.endswith(args.way)]
            want = ([n for n in some if ">" in n or "<" in n] or some)[0]
            runs[f"public {name}"], plans[name] = ways.made[want]._apply_native, want
            continue
        if name == "a again":
            if "b" not in plans or "named a" not in runs:
                continue  # shots: their ways are set in one operator
        else:
            want, way = named(op)
            runs[f"named {name}"], plans[name] = way._apply_native, want
        c = copy.copy(op)
        for k in ("_given", "_in_lines", "_whole", "_spends"):
            if k in op.__dict__:
                c.__dict__[k] = op.__dict__[k]
        _composed.force(c, dev, plans[name[0]])
        runs[f"public {name}"] = c
    if len(set(plans.values())) != 1:
        raise ValueError(f"two plans: {plans}")
    names, rng = list(runs), random.Random(412)
    ms, outs, images = {n: [] for n in names}, {n: [] for n in names}, {}
    for k in range(ROUNDS + 3):
        for n in rng.sample(names, len(names)):
            sync()
            t = time.perf_counter_ns()
            y = runs[n](x)
            sync()
            t = (time.perf_counter_ns() - t) / 1e6
            if k >= 3:
                ms[n].append(t)
                outs[n].append(y.data_ptr() % PAGE)
            elif k == 0:
                images[n] = y.clone()
            del y
    first = images[names[0]]
    apart = {n: float((v - first).norm() / first.norm()) for n, v in images.items()}
    out = dict(id=args.ids, reversed=args.reversed, plan=plans["a"], order=names)
    out |= dict(size=x.shape[-1], ms=ms, apart=apart, x_at=x.data_ptr() % PAGE, out_at=outs)
    out["lie_at"] = {n: runner.lying(made[n]["op"]) for n in "ab"}
    if card:
        out["ran"] = {n: runner.Row(dict(about={}), "cuda").st._ran(r, x) for n, r in runs.items()}
        out["peak_bytes"] = {n: runner.Row(dict(about={}), "cuda").st._peak(r, x, True)[1] for n, r in runs.items()}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="?", default=IDS)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--reversed", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--way", default="/ launches 1", help="the end of the plan's name")
    p.add_argument("--one", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.one:
        with args.out.open("a") as f:
            f.write(json.dumps(row(args)) + "\n")
        return
    for one in args.ids.split(","):
        ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), one]
        ask += ["--manifest", str(args.manifest), "--device", args.device, "--one"]
        ask += ["--way", args.way] + ["--reversed"] * args.reversed
        if subprocess.run(ask).returncode:
            print(one, "FAILED")
            continue
        r = json.loads(args.out.read_text().splitlines()[-1])
        print(one, "b first" if args.reversed else "a first", r["plan"], f"x at {r['x_at']}")
        for n, v in r["ms"].items():
            print(f"  {n:16} {median(v):8.3f} ms  image apart {r['apart'][n]:.1e}")
        for n, some in r["lie_at"].items():
            at = ", ".join(f"{t['name']} {t['at'] % PAGE}" for t in some)
            print(f"  {n}: {at}")


if __name__ == "__main__":
    main()
