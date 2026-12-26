"""Motion by the kernels the compiler writes against the handmade ones.

    python bench_motion_generated.py --device cuda

One rotation (alone, with coil maps, and its adjoint), the normal operator of one
shot with whole transforms and without the readout's (``MRLANG_COLUMNS``), and that
of three shots written as a sum of ``T.H @ N @ T``.  Every line is a process of its
own.  ``fused`` counts the line kernels that ran: 1 for a rotation, 0 where the
library has no such kernel and the plain ones ran instead.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import mrlang as mr
import torch
from bench_motion import SHAPE, VOXEL, measured, poses, scene, shots
from mrlang import _rigid, _runtime
from mrlang._linop import FFT, Ramp

CASES = {
    "rotation": ("hand", "generated"),
    "rotation, coils": ("hand", "generated"),
    "its adjoint": ("hand", "generated"),
    "one shot, normal": ("whole", "columns"),
    "one shot of random lines, normal": ("whole", "columns"),
    "three shots, normal": ("hand", "shots", "whole", "columns"),
    "three shots of random lines, normal": ("hand", "shots", "whole", "columns"),
}


def rotation(numbers):
    """Five passes of a transform, phases and the transform back."""
    made = None
    for j, axis in enumerate(_rigid.SHEAR_AXES):
        F = FFT(SHAPE, axes=(2 - axis,), centred=False)
        leg = F.H @ Ramp(SHAPE, numbers[j], 2 - axis) @ F
        made = leg if made is None else leg @ made
    return made


def random_lines(masks):
    """As many lines a shot, anywhere."""
    g = torch.Generator().manual_seed(1)
    each = int(masks.sum()) // len(masks)
    order = torch.randperm(masks[0].numel(), generator=g)
    out = torch.zeros(len(masks), masks[0].numel(), dtype=torch.bool)
    for s in range(len(masks)):
        out[s, order[s * each : (s + 1) * each]] = True
    return out.reshape(masks.shape)


def one(case, way, device, coils, repeats):
    maps, image = (t.to(device) for t in scene(SHAPE, coils))
    turns, shifts = poses(oblique=True)
    numbers = _rigid.shear_passes(turns, shifts, SHAPE, VOXEL).to(device)
    masks = shots()
    if "random" in case:
        masks = random_lines(masks)
    masks = masks.to(device)
    x = image
    if "shot" not in case:
        T = (
            mr.RigidTransform(SHAPE, VOXEL, turns[0], shifts[0])
            if way == "hand"
            else rotation(numbers[0])
        )
        C = mr.Coils(maps, SHAPE)
        A = T if case == "rotation" else C @ T
        if "adjoint" in case:
            x, A = C(image), A.H
    elif way in ("hand", "shots"):  # "shots": what `ShotSense` chooses itself
        A = mr.ShotSense(maps, masks, VOXEL).posed(turns, shifts).N
    else:
        parts = [mr.Sense(maps, mask=m[:, :, None].float()).N for m in masks]
        A = parts[0]
        if "three" in case:
            turned = [rotation(n) for n in numbers]
            pairs = list(zip(turned, parts, strict=True))

            def A(x):
                return sum(T.H(N(T(x))) for T, N in pairs)

    before = dict(_runtime.LINE_CALLS)
    y = A(x)
    ran = {k: v - before[k] for k, v in _runtime.LINE_CALLS.items()}
    kept = f"bench_generated_{case}_{device}_{coils}.pt".replace(" ", "_")
    kept = os.path.join(tempfile.gettempdir(), kept)
    off = None
    if way in ("hand", "whole") and not ("three" in case and way == "whole"):
        torch.save(y.cpu(), kept)
    elif os.path.exists(kept):
        want = torch.load(kept)
        off = f"{float((y.cpu() - want).norm() / want.norm()):.1e}"
    del y
    print(json.dumps({**measured(lambda: A(x), device, repeats), "off": off, **ran}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--case")
    parser.add_argument("--way")
    args = parser.parse_args()
    if args.way:
        return one(args.case, args.way, args.device, args.coils, args.repeats)
    # The answers that the ways are compared by, a volume each, go when this ends.
    with tempfile.TemporaryDirectory(prefix="bench_generated_") as kept:
        for case, ways in CASES.items():
            for way in ways:
                columns = {"columns": "1", "whole": "0"}.get(way)
                env = {
                    **os.environ,
                    "TMPDIR": kept,
                    **({"MRLANG_COLUMNS": columns} if columns else {}),
                }
                if way in ("hand", "shots"):
                    env["MRLANG_SHOTS_BY_HAND"] = "1" if way == "hand" else ""
                again = [sys.executable, __file__, "--case", case, "--way", way]
                again += ["--device", args.device, "--coils", str(args.coils)]
                again += ["--repeats", str(args.repeats)]
                ran = subprocess.run(again, env=env, capture_output=True, text=True)
                said = (ran.stdout if ran.returncode == 0 else ran.stderr).strip()
                print(f"{case} | {way} | {said.splitlines()[-1]}", flush=True)


if __name__ == "__main__":
    main()
