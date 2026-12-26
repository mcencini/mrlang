"""Volumes with few slices, read out whole: planes in the card's cache or passes over
its memory (``pays`` in runtime/cuda/lines/planes.h), a process each.

    python bench/thin.py --lock ~/a40.lock --out thin.jsonl [--shapes 40x256x256x8,...]
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
#: Shapes (z, y, readout, coils) that no number of the rule was fitted to.
SHAPES = """20x256x256x8 36x256x256x8 56x256x256x8 80x256x256x8 112x256x256x8
160x256x256x8 48x192x192x8 96x192x192x8 128x192x192x4 80x128x256x8
128x128x192x8 64x320x320x8 32x432x496x12 224x144x160x2 128x192x384x2
256x80x256x8 256x64x192x16"""
#: MRLANG_PLANES: as the rule says, wherever they fit, never.
WAYS = {"default": None, "planes": "1", "passes": "0"}


def timed(shape) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    import mrlang as mr
    import torch

    z, y, x, coils = shape
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(coils, z, y, x, dtype=torch.complex64, generator=g).cuda()
    mask = (torch.rand(z, y, 1, generator=g) < 0.3).float().cuda()
    N = mr.Sense(maps, mask=mask).N
    image = torch.randn(z, y, x, dtype=torch.complex64, generator=g).cuda()
    for _ in range(3):
        N(image)
    took, began = [], time.perf_counter()
    torch.cuda.synchronize()
    while len(took) < 7 or time.perf_counter() - began < 0.7:
        t = time.perf_counter()
        N(image)
        torch.cuda.synchronize()
        took.append(1e3 * (time.perf_counter() - t))
    # The image too: a kernel that does nothing is the fastest of all.
    axes, right = (-3, -2, -1), torch.zeros_like(image)
    uncentred = torch.fft.ifftshift(mask, dim=axes)
    for m in maps:
        k = torch.fft.fftn(torch.fft.ifftshift(m * image, dim=axes), dim=axes)
        back = torch.fft.fftshift(torch.fft.ifftn(uncentred * k, dim=axes), dim=axes)
        right += m.conj() * back
    off = float((N(image) - right).norm() / right.norm())
    if not off < 1e-5:
        sys.exit(f"a wrong image, {off:.1e} off, for {shape}")
    return {"ms": round(sorted(took)[len(took) // 2], 3), "least_ms": min(took)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lock", help="a file that whoever uses the card holds")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--shapes", default=",".join(SHAPES.split()))
    parser.add_argument("--child")
    args = parser.parse_args()
    if args.child:
        print(json.dumps(timed([int(n) for n in args.child.split("x")])))
        return
    for shape in args.shapes.split(","):
        row = {"shape": shape}
        for way, asked in WAYS.items():
            env = {k: v for k, v in os.environ.items() if k != "MRLANG_PLANES"}
            env |= {"MRLANG_WISDOM": "0"}
            if asked is not None:
                env["MRLANG_PLANES"] = asked
            call = [sys.executable, __file__, "--child", shape]
            if args.lock:
                call = ["flock", args.lock, *call]
            said = subprocess.run(call, capture_output=True, text=True, env=env)
            if said.returncode:
                sys.exit(said.stderr)
            row[way] = json.loads(said.stdout.splitlines()[-1])["ms"]
        row["lost"] = round(row["default"] / min(row["planes"], row["passes"]) - 1, 3)
        print(json.dumps(row), flush=True)
        if args.out:
            with args.out.open("a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
