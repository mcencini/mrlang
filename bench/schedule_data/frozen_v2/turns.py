"""How long one and the same call takes, by what goes on around it (issue 412).

    turns.py OUT.jsonl --manifest dev.json [--device cpu] [IDS]

Of each row the separate kernels and the best way that a call may take, both forced by
``_composed.force`` on copies of one operator, so on the same arrays, and called as a user
calls them.  Microseconds a call, five turns each in changing order:
a  50 calls in a queue and one wait at the end
b  50 calls, each waited for
c  as b, with a call of the other one, waited for, between two calls and not timed
d  a call after 50 ms of rest (10 a turn)
e  as c, and the image compared between two calls, as the rounds of runner.py do
``launches``: those of one call with the card's own time."""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

BEST = {
    "c01-52": "given / 2d 8*[line1(1|0) inner line1(0|1)] / launches 8",
    "c11-52": "given / 2d 8*[line1(1|0) inner line1(0|1)] / planes 4",
    "c00-39": "given / 2d 128*[line1(1|0) read(0|1)] / launches 128",
    "c10-42": "given / 2d 128*[line1(1|0) pick(0|1)] / launches 128",
}
CALLS, TURNS = 50, 5


def row(args) -> dict:
    import torch

    import runner

    card = args.device == "cuda"
    sync = torch.cuda.synchronize if card else lambda: None
    made = runner.Row(dict(about={}), args.device)
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    torch.set_num_threads(1)
    case = runner.as_shots_are(cases.make(manifest, args.ids, runner.Once(made.dev)))
    op, x = case["op"], case["x"]
    best = args.way or BEST[args.ids]
    runs = {"kernels": made._forced(op, "K"), "best": made._forced(op, best)}
    images = {n: run(x).clone() for n, run in runs.items()}
    apart = made.distance(images["best"], images["kernels"])[0]

    def timed(run) -> float:
        sync()
        t = time.perf_counter_ns()
        y = run(x)
        sync()
        t = time.perf_counter_ns() - t
        del y
        return t / 1e3

    def a(run, _):
        sync()
        t = time.perf_counter_ns()
        for _ in range(CALLS):
            run(x)
        sync()
        return (time.perf_counter_ns() - t) / 1e3 / CALLS

    def b(run, _):
        t = time.perf_counter_ns()
        for _ in range(CALLS):
            run(x)
            sync()
        return (time.perf_counter_ns() - t) / 1e3 / CALLS

    def c(run, other):
        out = []
        for _ in range(CALLS):
            timed(other)
            out.append(timed(run))
        return median(out)

    def d(run, _):
        out = []
        for _ in range(10):
            time.sleep(0.05)
            out.append(timed(run))
        return median(out)

    def e(run, other):
        out = []
        for _ in range(CALLS):
            y = other(x)
            made.distance(y, images["kernels"])
            del y
            out.append(timed(run))
        return median(out)

    how, rng = dict(a=a, b=b, c=c, d=d, e=e), random.Random(412)
    us = {n: {h: [] for h in how} for n in runs}
    todo = [(n, h) for n in runs for h in how]
    for n, h in todo:  # once for nothing
        how[h](runs[n], runs["best" if n == "kernels" else "kernels"])
    for _ in range(TURNS):
        for n, h in rng.sample(todo, len(todo)):
            other = runs["best" if n == "kernels" else "kernels"]
            us[n][h].append(how[h](runs[n], other))
    out = dict(id=args.ids, best=best, us=us, apart=apart)
    if card:
        out["launches"] = {n: made.st._ran(r, x) for n, r in runs.items()}
        out["peak_bytes"] = {n: made.st._peak(r, x, True)[1] for n, r in runs.items()}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="?", default=",".join(BEST))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--way", help="in place of the row's own")
    p.add_argument("--one", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.one:
        with args.out.open("a") as f:
            f.write(json.dumps(row(args)) + "\n")
        return
    for one in args.ids.split(","):
        ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), one]
        ask += ["--manifest", str(args.manifest), "--device", args.device, "--one"]
        ask += ["--way", args.way] if args.way else []
        if subprocess.run(ask).returncode:
            print(one, "FAILED")
            continue
        r = json.loads(args.out.read_text().splitlines()[-1])
        print(one, r["best"], f"images apart {r['apart']:.1e}")
        print("  us a call   queue  waited  between    rest  compared   trial (a+b)/2")
        for n, us in r["us"].items():
            m = [median(us[h]) for h in "abcde"]
            line = " ".join(f"{v:7.1f}" for v in m)
            print(f"  {n:9} {line}   {(m[0] + m[1]) / 2:7.1f}")
        for n, some in r.get("launches", {}).items():
            total = sum(k["us"] for k in some)
            print(f"  {n}: {len(some)} launches, {total:.1f} us on the card, "
                  f"peak {r['peak_bytes'][n] / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
