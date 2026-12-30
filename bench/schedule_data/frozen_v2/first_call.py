"""What the first call's trial reads, by what our runner does around it (issue 412).

    first_call.py OUT.jsonl [IDS] --manifest dev.json [--starts 3]

A process and cold wisdom for each: ``plain``, the call as a user makes it; ``look``, with
runner.py's thread beside it that asks the driver for the free memory each millisecond;
``two``, with the second encoding made before; ``both``, as runner.py does it."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HOW = ("plain", "look", "two", "both")


def one(args) -> dict:
    import torch

    import runner
    from mrlang import _composed

    made = runner.Row(dict(about={}), args.device)
    cases, manifest = runner.cases_module(), json.loads(args.manifest.read_text())
    once = runner.Once(made.dev)
    torch.set_num_threads(1)
    kept = []
    for _ in range(2 if args.how in ("two", "both") else 1):
        once.at = 0
        kept.append(runner.as_shots_are(cases.make(manifest, args.ids, once)))
    op, x = kept[0]["op"], kept[0]["x"]
    if args.device == "cuda":
        torch.cuda.synchronize()
    if args.how in ("look", "both"):
        made.first(op, x, watched=True)
    else:
        made.runtime._give_back()
        op(x)
    told = _composed.told(op, torch.device(args.device, *[0] * (args.device == "cuda")))
    return dict(id=args.ids, how=args.how, selected=told["selected"], trial=told["trial_ms"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="?", default="c00-17,c00-42,c00-52")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--starts", type=int, default=3)
    p.add_argument("--how", help="of this program's own processes")
    args = p.parse_args()
    if args.how:
        with args.out.open("a") as f:
            f.write(json.dumps(one(args)) + "\n")
        return
    for i in args.ids.split(","):
        found = {h: [] for h in HOW}
        for _ in range(args.starts):
            for how in HOW:
                ask = [sys.executable, str(Path(__file__).resolve()), str(args.out), i]
                ask += ["--manifest", str(args.manifest), "--device", args.device, "--how", how]
                with tempfile.TemporaryDirectory() as cold:
                    env = os.environ | {"MRLANG_WISDOM": str(Path(cold) / "wisdom")}
                    if subprocess.run(ask, env=env).returncode:
                        print(i, how, "FAILED")
                        continue
                found[how].append(json.loads(args.out.read_text().splitlines()[-1]))
        print(i)
        for n in dict.fromkeys(n for rs in found.values() for r in rs for n in r["trial"]):
            for how, rs in found.items():
                print(f"  {how:6}" + " ".join(f"{r['trial'].get(n, 0):.3f}" for r in rs) + f"  {n}")


if __name__ == "__main__":
    main()
