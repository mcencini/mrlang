"""Lines of shots by hand (runtime/cuda/shots.cu) against the compiler's kernels.

    cd CODE/src/tests; PYTHONPATH=CODE/src:CODE/src/tests python shots_ways.py [--device cpu --small]

Every case a process: ms (median of 9), MiB beside the operands as PyTorch counts them and
as the card's driver does, and how far the answers are from those by hand.
Needs the module `shots` for "hand" (tools/build_modules.py --only shots).
"""
import argparse, itertools, json, os, subprocess, sys, tempfile
import torch
import mrlang as mr
from bench_motion import SHAPE, VOXEL, measured, poses, scene, shots
from bench_motion_generated import random_lines
from card_memory import peak


def one(a):
    shape = (16, 96, 80) if a.small else SHAPE
    maps, x = scene(shape, a.coils)
    more = {}
    if a.kernels:
        from mrlang._coils import coil_kernels
        maps = torch.cat([coil_kernels(m[None], a.kernels) for m in maps])
        more = {"kernels": True, "image_shape": shape}
    masks = shots(shape)
    masks = random_lines(masks) if a.random else masks
    maps, x = maps.to(a.device), x.to(a.device)
    A = mr.ShotSense(maps, masks, VOXEL, **more).posed(*poses(oblique=True))
    y = A(x)
    said = {"coils": a.coils, "kernels": a.kernels, "random": a.random, "way": a.way}
    for name, f in (("A", lambda: A(x)), ("AH", lambda: A.H(y)), ("N", lambda: A.N(x))):
        said[name] = measured(f, a.device, 9)
        if a.device == "cuda":
            said[name]["arrays, driver"] = [round(v) for v in peak(f)]
        kept = f"{a.keep}/{a.coils}_{a.kernels}_{a.random}_{name}.pt"
        out = f().cpu()
        if a.way == "hand":
            torch.save(out, kept)
        elif os.path.exists(kept):
            want = torch.load(kept)
            said[name]["off"] = f"{float((out - want).norm() / want.norm()):.1e}"
    print(json.dumps(said), flush=True)


p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda")
p.add_argument("--small", action="store_true")
p.add_argument("--coils", type=int)
p.add_argument("--kernels", type=int, default=0)
p.add_argument("--random", action="store_true")
p.add_argument("--way")
p.add_argument("--keep")
a = p.parse_args()
if a.way:
    one(a)
else:
    with tempfile.TemporaryDirectory() as keep:
        for coils, kernels, rand in itertools.product((12, 32), (0, 24), (False, True)):
            for way, says in (("hand", "1"), ("compiler", "0")):
                again = [sys.executable, __file__, "--device", a.device, "--keep", keep]
                again += ["--coils", str(coils), "--kernels", str(kernels), "--way", way]
                again += ["--random"] * rand + ["--small"] * a.small
                env = {**os.environ, "MRLANG_SHOTS_BY_HAND": says}
                ran = subprocess.run(again, env=env, capture_output=True, text=True)
                text = ran.stdout if ran.returncode == 0 else ran.stderr
                print(text.strip().splitlines()[-1], flush=True)
