"""Whole calls of ``ShotSense``, for two builds beside each other.

    shot_calls.py KEEP OUT.jsonl [--sizes 192,256] [--device cpu]     a build, by PYTHONPATH
    shot_calls.py --compare OUT_A.jsonl OUT_B.jsonl

A volume (25 % and 3 % of the lines a shot) and a slab of 32 planes with a matrix over the
slices, 4 coils, 4 shots in poses of their own; ``A``, ``A.H`` and ``A.N``.  A process and
cold wisdom for each.  The ways that the shots go, first call, 21 warm calls waited for,
peak beside what was held (schedule_times._peak).  The images are kept in the folder KEEP by
the first build and compared with by the second: delete it after."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

CASES = ("volume 25 %", "volume 3 %", "slab 25 %", "slab 3 %")


def one(args) -> dict:
    import torch

    import mrlang as mr
    import schedule_times

    card, n = args.device == "cuda", int(args.one[0])
    case, way = args.one[1:]
    device = torch.device(args.device)
    sync = torch.cuda.synchronize if card else lambda: None
    rng = torch.Generator().manual_seed(412)
    z = n if "volume" in case else min(32, n)
    rows = z if "volume" in case else 30
    share = 0.25 if "25" in case else 0.03

    def noise(*shape):
        return torch.randn(shape, dtype=torch.complex64, generator=rng)

    owner = torch.rand((rows, n), generator=rng)
    masks = torch.stack([(owner >= s * share) & (owner < (s + 1) * share) for s in range(4)])
    more = {} if rows == z else {"slice_phase": noise(z, rows) / z**0.5}
    S = mr.ShotSense(noise(4, z, n, n).to(device), masks, (1.0, 1.0, 1.0), **more)
    angle = torch.tensor([0.0, 0.02, -0.03, 0.05])
    turns = torch.eye(3).repeat(4, 1, 1)
    turns[:, 0, 0] = turns[:, 1, 1] = angle.cos()
    turns[:, 1, 0], turns[:, 0, 1] = angle.sin(), -angle.sin()
    shifts = 2 * torch.rand((4, 3), generator=rng) - 1
    A = S.posed(turns, shifts)
    op = {"A": A, "AH": A.H, "N": A.N}[way]
    x = noise(*op.ishape).to(device)
    sync()
    t = time.perf_counter()
    y = op(x)
    sync()
    first = time.perf_counter() - t
    ms = []
    for _ in range(23):
        sync()
        t = time.perf_counter()
        y = op(x)
        sync()
        ms.append(1e3 * (time.perf_counter() - t))
    y, peak = schedule_times._peak(op, x, card)
    went = [[str(k[0]), k[-1], [name for name, _ in v]] for k, v in S._still._ways.items()]
    kept = args.keep / f"{n}-{case}-{way}.pt".replace(" ", "_").replace("%", "")
    if kept.exists():
        want = torch.load(kept).to(device)
        off = float((y - want).norm() / want.norm())
    else:
        off = None
        torch.save(y.cpu(), kept)
    return dict(size=n, case=case, way=way, first_s=first, ms=ms[2:], peak_bytes=peak,
                went=went, off=off)


def compare(a: Path, b: Path) -> None:
    A, B = ({(r["size"], r["case"], r["way"]): r for r in map(json.loads, p.open())} for p in (a, b))
    print("| size | case | | warm, ms | first, s | peak, MiB | images apart | ways |")
    print("|---|---|---|---|---|---|---|---|")
    mib = lambda r: "-" if r["peak_bytes"] is None else f"{r['peak_bytes'] / 2**20:.0f}"
    names = lambda r: "; ".join(w[2][0] or "?" for w in r["went"]) or "no choice"
    for k, r in A.items():
        q = B[k]
        old, new = median(r["ms"]), median(q["ms"])
        ways = names(r) if names(r) == names(q) else f"{names(r)} -> {names(q)}"
        off = next((v["off"] for v in (q, r) if v["off"] is not None), None)
        print(f"| {k[0]} | {k[1]} | {k[2]} | {old:.2f} / {new:.2f} ({new / old - 1:+.1%}) | "
              f"{r['first_s']:.2f} / {q['first_s']:.2f} | {mib(r)} / {mib(q)} | {off} | {ways} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("keep", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sizes", default="192,256")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--one", nargs=3, help="of this program's own processes")
    args = p.parse_args()
    if args.compare:
        return compare(args.keep, args.out)
    if args.one:
        with args.out.open("a") as f:
            f.write(json.dumps(one(args)) + "\n")
        return
    args.keep.mkdir(exist_ok=True)
    for n in args.sizes.split(","):
        for case in CASES:
            for way in ("A", "AH", "N"):
                ask = [sys.executable, str(Path(__file__).resolve()), str(args.keep),
                       str(args.out), "--device", args.device, "--one", n, case, way]
                with tempfile.TemporaryDirectory() as cold:
                    env = os.environ | {"MRLANG_WISDOM": str(Path(cold) / "wisdom")}
                    if subprocess.run(ask, env=env).returncode:
                        print(n, case, way, "FAILED")


if __name__ == "__main__":
    main()
