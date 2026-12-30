"""Does a call use an array that a trial has given back?  With no luck needed: whatever
the clean-up behind a trial lets go of is overwritten first, PyTorch gives freed arrays
back to the driver at once, new arrays full of NaN take the places, and the calls behind
the trial are held against the reference.  A program stopped by the card is a finding.

    python bench/schedule_data/frozen_v2/freed.py --manifest dev.json --only c00-09,x-08
    python bench/schedule_data/frozen_v2/freed.py --small   # every way made to win

``--small`` takes coil maps from k-space kernels, the products in which c8ea5cee read
what was gone; it has to say WRONG there.
"""

import argparse
import collections
import gc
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


def overwriting(leave, dropped: list):
    """``leave``, and then 1e9 into every array that nobody holds any more."""
    import torch

    def tensors() -> list:
        with torch.no_grad():
            return [t for t in gc.get_objects() if type(t) is torch.Tensor and t.numel()]

    def watched(*a):
        mine = [t.detach() for t in tensors() if t.layout == torch.strided]
        out = leave(*a)
        gc.collect()
        left = collections.Counter(t.untyped_storage().data_ptr() for t in mine)
        for t in mine:
            store = t.untyped_storage()
            others = torch._C._storage_Use_Count(store._cdata) - left[store.data_ptr()]
            if others == HELD and (t.is_floating_point() or t.is_complex()):
                t.fill_(1e9)
                dropped.append(store.nbytes())
        return out

    return watched


HELD = 1  # by the name of the storage above


def small(device: str) -> int:
    """Maps from kernels, small, with and without a basis; every way wins once."""
    import itertools

    import mrlang as mr
    import torch
    from mrlang import _choices, _composed

    dev = torch.device("cuda", 0) if device == "cuda" else torch.device("cpu")
    gc.collect()
    gc.freeze()  # what PyTorch is made of need not be looked at each time
    leave, bad, calls, dropped = _composed._leave, 0, 0, []
    took, name = [], None

    def pick(what, case, costs, runs, *_, **__):
        if what != "passes":
            return next(iter(costs))
        for run in runs().values():
            run()
        took[:] = costs
        return name if name in costs else next(iter(costs))

    _choices.pick, _choices.tries = pick, lambda: True
    torch.manual_seed(1)
    for basis, lines, which in itertools.product((True, False), ("", "0"), "AHN"):
        os.environ["MRLANG_LINES"] = lines
        if basis:
            kernels, how = torch.randn(9, 1, 6, dtype=torch.complex64), {}
            image, frames = (3, 1, 9, 8), (3, 6, 1, 8)
            how["basis"] = [None, torch.randn(1, 6, dtype=torch.complex64).to(dev)]
        else:
            kernels, how = torch.randn(3, 1, 3, 2, dtype=torch.complex64), {}
            image = frames = 2, 10, 10, 10
        how["mask"] = (torch.rand(frames) < 0.5).float().to(dev)
        kernels = kernels.to(dev)

        def whole():
            A = mr.Sense(kernels, kernels=True, image_shape=image, **how)
            return {"A": A, "H": A.H, "N": A.N}[which]

        x = torch.randn(whole().ishape, dtype=torch.complex64).to(dev)
        _composed._leave, name = leave, None
        want = whole()(x)
        _composed._leave = overwriting(leave, dropped)
        for name in list(dict.fromkeys([*took, _composed.PARTS])):
            for budget in (None, 8 * max(x.numel(), want.numel())):
                with mr.memory(budget=budget):
                    op = whole()
                    for k in range(3):
                        y = op(x)
                        off = float((y - want).norm() / want.norm())
                        calls += 1
                        if not off < 1e-5:
                            bad += 1
                            kind = "basis" if basis else "volumes"
                            print(f"WRONG {which}, {kind}, {name}, call {k}: {off:.1e}", flush=True)
    print(f"small: {bad} wrong of {calls} calls, {len(dropped)} arrays overwritten")
    return bad


def one(manifest: dict, name: str, device: str) -> dict:
    import torch
    from mrlang import _choices, _composed
    from runner import Once, cases_module

    dev = torch.device("cuda", 0) if device == "cuda" else torch.device("cpu")
    cases = cases_module()
    dropped, inside, gone = [], [], []
    leave, give = getattr(_composed, "_leave", None), _choices._give_back

    over = overwriting(leave, gone) if leave is not None else None

    def counted(*a):
        if inside:
            dropped.append(1)
        return give(*a)

    def watched(*a):
        inside.append(1)
        try:
            return over(*a)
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
        overwritten=[len(gone), sum(gone)],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path)
    p.add_argument("--small", action="store_true", help="small products, every way")
    p.add_argument("--only", help="ids that begin with one of these")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--row", action="store_true", help="of this program's own processes")
    args = p.parse_args()
    if args.small:
        os.environ["MRLANG_WISDOM"] = tempfile.mkdtemp() + "/wisdom"
        sys.exit(small(args.device) > 0)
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
            f"{'arrays' if got['dropped'] else 'nothing'}, {got['overwritten'][0]} overwritten "
            f"({got['overwritten'][1] / 2**20:.1f} MiB); {got['way']}",
            flush=True,
        )
    print(f"{bad} bad")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
