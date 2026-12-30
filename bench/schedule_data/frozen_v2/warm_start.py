"""Does a second process with the wisdom of the first take the same way without a trial?

    warm_start.py OUT.jsonl IDS --manifest dev.json [--again 2]

For each row an empty wisdom file, then processes one after the other that all keep to it:
the first call (ms), what the shots went by, what decided it, the trial's times where there was
a trial, and nine calls after it."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median


def row(args) -> dict:
    import torch

    import runner
    from mrlang import _choices

    ran, plain = [], _choices._in_turns

    def in_turns(ways, *a, **k):
        ran.append(list(ways))
        return plain(ways, *a, **k)

    _choices._in_turns = in_turns
    made = runner.Row(dict(about={}), "cuda")
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    torch.set_num_threads(1)
    case = runner.as_shots_are(cases.make(manifest, args.ids, runner.Once(made.dev)))
    op, x = case["op"], case["x"]
    shots = runner.Shots.of(op)
    ms = []
    for _ in range(10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = op(x)
        torch.cuda.synchronize()
        ms.append(1e3 * (time.perf_counter() - t))
        del y
    told = shots.told()
    return dict(id=args.ids, first_ms=ms[0], later_ms=ms[1:], selected=told["selected"],
                decision=told["decision"], trial_ms=told.get("trial_ms"),
                by_passes=told.get("by_passes"), trials_run=ran)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--again", type=int, default=2)
    p.add_argument("--one", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.one:
        with args.out.open("a") as f:
            f.write(json.dumps(row(args)) + "\n")
        return
    for one in args.ids.split(","):
        with tempfile.TemporaryDirectory() as cold:
            env = os.environ | {"MRLANG_WISDOM": str(Path(cold) / "wisdom")}
            for k in range(1 + args.again):
                ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), one]
                if subprocess.run([*ask, "--one", "--manifest", str(args.manifest)], env=env).returncode:
                    print(one, "FAILED")
                    break
                r = json.loads(args.out.read_text().splitlines()[-1])
                print(one, "process", k + 1, f"first {r['first_ms']:.0f} ms, later {median(r['later_ms']):.2f} ms;",
                      r["decision"], r["selected"], "by passes", r["by_passes"], "trials run", len(r["trials_run"]),
                      {n: round(v, 3) for n, v in (r["trial_ms"] or {}).items()})


if __name__ == "__main__":
    main()
