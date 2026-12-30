"""Does a call use an array that a trial has given back?  With no luck needed: PyTorch
gives every freed array back to the driver at once (on a processor glibc overwrites it),
new arrays full of NaN take the places, and the calls behind the trial are held against
the first and against the reference.  A program stopped by the card is a finding too.

    python bench/schedule_data/frozen_v2/freed.py --manifest dev.json --only c00-09,x-08
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.append(str(HERE.parents[3]))  # behind the tree under test
SIZES = [4096 * 3**k for k in range(11)]  # to 242 MB


def one(manifest: dict, name: str, device: str) -> dict:
    import torch
    from mrlang import _choices, _composed
    from runner import Once, cases_module

    dev, cases = torch.device(device), cases_module()
    dropped, inside = [], []
    leave, give = getattr(_composed, "_leave", None), _choices._give_back

    def counted(*a):
        if inside:
            dropped.append(1)
        return give(*a)

    def watched(*a):
        inside.append(1)
        try:
            return leave(*a)
        finally:
            inside.pop()

    _choices._give_back = counted
    if leave is not None:
        _composed._leave = watched

    def make():
        torch.set_num_threads(1)
        try:
            return cases.make(manifest, name, Once(dev))
        finally:
            torch.set_num_threads(os.cpu_count() // 2 or 1)

    def filled() -> list:
        return [torch.full((n // 4,), torch.nan, device=dev) for n in SIZES for _ in (1, 2)]

    def off(y, want) -> float:
        v = float((y.reshape(want.shape) - want).norm() / want.norm())
        return v if v == v else 1e30

    a = make()
    op, x = a["op"], a["x"]
    images, taken = [op(x).cpu()], filled()
    for k in range(6):
        images.append(op(x).cpu())
        if k == 2:  # and once more with the places given back in between
            taken.clear()
            taken += filled()
    b = make()
    want = (a["reference"] or b["by_hand"])(x).cpu()
    choice = op._kept.get(("choice", dev)) or {}
    return dict(
        errors=[off(y, want) for y in images],
        apart=[off(y, images[0]) for y in images[1:]],
        way=str(choice.get("name") or choice.get("decision")),
        dropped=len(dropped),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--only", required=True, help="ids that begin with one of these")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--row", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.row:
        print("ROW " + json.dumps(one(manifest, args.only, args.device)), flush=True)
        os._exit(0)
    bad = 0
    for name in (c["id"] for c in manifest["cases"]):
        if not name.startswith(tuple(args.only.split(","))):
            continue
        with tempfile.TemporaryDirectory() as d:
            env = os.environ | dict(MRLANG_WISDOM=f"{d}/wisdom", MRLANG_CACHE=d)
            env |= dict(PYTORCH_NO_CUDA_MEMORY_CACHING="1", CUDA_LAUNCH_BLOCKING="1")
            if args.device == "cpu":
                env["MALLOC_PERTURB_"] = "165"
            ask = [sys.executable, str(HERE), "--manifest", str(args.manifest), "--row"]
            ask += ["--only", name, "--device", args.device]
            r = subprocess.run(ask, env=env, capture_output=True, text=True)
        said = [line[4:] for line in r.stdout.splitlines() if line.startswith("ROW ")]
        if not said:
            bad += 1
            last = (r.stderr.strip().splitlines() or ["nothing said"])[-1][:200]
            print(f"STOPPED {name}: exit {r.returncode}, {last}", flush=True)
            continue
        got = json.loads(said[0])
        wrong = max(got["errors"]) > 1e-5 or max(got["apart"]) > 1e-5
        bad += wrong
        print(
            f"{'WRONG' if wrong else 'right'} {name}: worst error {max(got['errors']):.1e}, "
            f"from the first image {max(got['apart']):.1e}, trial gave back "
            f"{'arrays' if got['dropped'] else 'nothing'}; {got['way']}",
            flush=True,
        )
    print(f"{bad} bad")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
