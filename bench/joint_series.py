"""A series under a prior across its frames, from a file to a file (``mr.joint_series``)
and with everything in memory: time, and memory beside the program.

    python bench/joint_series.py --case mb1mm --frames 100 --memory 256
    python bench/joint_series.py --all

``memory`` is MiB for the images in work; without it all is in memory, read, solved and
written as a script does.  12 coils, the cases of src/tests/bench_epi.py.  ``error`` is
against the images made in memory, where there are any in the folder.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "tests"), str(ROOT / "tools")]
import mrlang as mr  # noqa: E402
from bench_epi import CASES, lattice, rss, rss_reset, scene  # noqa: E402

RUNS = [
    *[("mb1mm", w, 200, m) for w in ("llr", "tv") for m in (None, 1024, 256, 64)],
    *[("hcp", "llr", 300, m) for m in (None, 256, 64)],
    ("lam3d", "llr", 20, 1024),
]


def run(case, way, frames, memory, iters, folder, device="cpu", cg_iters=None):
    if min(frames, iters) < 1 or (memory is not None and memory <= 0):
        raise ValueError("positive frames, iterations and memory required")
    card = device == "cuda"
    if card and not torch.cuda.is_available():
        raise RuntimeError("joint series replay needs a CUDA device")
    torch.manual_seed(151)
    shape, ry, rz, pf = CASES[case]
    maps, image = scene(shape, 12)
    A = mr.Sense(maps, mask=lattice(shape, ry, rz, pf)[:, :, None].float())
    y = A(image)
    folder = pathlib.Path(folder)
    data = folder / f"joint-{case}-{frames}.npy"
    if not data.exists():
        g, noise = torch.Generator().manual_seed(0), 0.05 * y.abs().max()
        kept = np.lib.format.open_memmap(data, "w+", "c8", (frames, *y.shape))
        for i in range(frames):
            some = torch.randn(y.shape, dtype=y.dtype, generator=g) * (y != 0)
            kept[i] = (y * (1 + 0.1 * (i % 7)) + noise * some).numpy()
        kept.flush()
        del kept
    b = A.H(y)
    step = 0.95 / mr.max_eig(A.N, b)
    if way == "llr":
        prior = mr.priors.LocallyLowRank((-3, -2, -1), 1e-3 * float(b.abs().max()))
        how = {"iters": iters, "step": step}
    else:
        prior = mr.priors.TotalVariation(0, 1e-3 * float(b.abs().max()))
        how = {"iters": iters, "cg_iters": 3}
        if cg_iters is not None:
            how.update(cg_iters=cg_iters, cg_tol=0.0)
    solve = mr.fista if way == "llr" else mr.admm
    solve(A.N, b[None].repeat(8, 1, 1, 1).to(device), prior, **(how | {"iters": 2}))
    with open(data, "rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    name = f"joint-{case}-{way}-{frames}-{iters}"
    if way == "tv" and cg_iters is not None:
        name += f"-fixed{cg_iters}"
    whole = folder / f"{name}-cpu-whole.npy"
    mode = "whole" if memory is None else str(memory)
    out = folder / f"{name}-{device}-{mode}.npy"
    if card:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    rss_reset()
    before = rss("VmRSS")
    t = time.perf_counter()
    if memory is None:
        # The images at once, but the samples a frame at a time.
        given = mr.series(lambda b: b, np.load(data, mmap_mode="r"), prepare=A.H)
        np.save(out, solve(A.N, given.to(device), prior, **how).cpu().numpy())
    else:
        given = np.load(data, mmap_mode="r")
        how |= {"memory": memory << 20, "scratch": str(folder), "prepare": A.H}
        mr.joint_series(A.N, given, prior, out, device=device, **how)
    if card:
        torch.cuda.synchronize()
    took = time.perf_counter() - t
    row = {
        "case": case,
        "device": device,
        "way": way,
        "frames": frames,
        "iters": iters,
        "cg_iters": how.get("cg_iters"),
        "allowed_MiB": memory,
        "seconds": took,
        "peak_MiB": round(rss("VmHWM") - before),
        "images_MiB": round(frames * image.numel() * 8 / 2**20),
    }
    if card:
        peak = torch.cuda.max_memory_allocated()
        row.update(
            allocated_peak_bytes=peak,
            added_peak_bytes=peak - base,
            reserved_peak_bytes=torch.cuda.max_memory_reserved(),
        )
    if out != whole and whole.exists():
        a, b = (np.load(p, mmap_mode="r") for p in (out, whole))
        off = sum(float(np.linalg.norm(p - q)) ** 2 for p, q in zip(a, b, strict=True))
        size = sum(float(np.linalg.norm(q)) ** 2 for q in b)
        if not np.isfinite(off) or not np.isfinite(size) or size <= 0:
            raise ValueError("invalid joint series result or reference")
        row["error"] = (off / size) ** 0.5
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="mb1mm")
    parser.add_argument("--way", choices=("llr", "tv"), default="llr")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--memory", type=int)
    parser.add_argument(
        "--cg-iters", type=int, help="fixed TV inner iterations with zero tolerance"
    )
    parser.add_argument("--folder", default="/tmp")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--all", action="store_true")
    a = parser.parse_args()
    if not a.all:
        given = (
            a.case,
            a.way,
            a.frames,
            a.memory,
            a.iters,
            a.folder,
            a.device,
            a.cg_iters,
        )
        print(json.dumps(run(*given)))
        return
    for case, way, frames, memory in RUNS:
        command = [sys.executable, __file__, "--case", case, "--way", way]
        command += ["--frames", str(frames), "--folder", a.folder]
        command += ["--device", a.device, "--iters", str(a.iters)]
        if a.cg_iters is not None:
            command += ["--cg-iters", str(a.cg_iters)]
        command += [] if memory is None else ["--memory", str(memory)]
        # So that freed memory goes back, and the peak is what is in use.
        env = os.environ | {"MALLOC_MMAP_THRESHOLD_": "1048576"}
        done = subprocess.run(command, capture_output=True, text=True, env=env)
        if done.returncode:
            raise RuntimeError(done.stderr[-1000:])
        print(done.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
