"""Large EPI on a card, what ``src/tests/bench_epi.py`` does not time: an EPI field map
(``field``), stacks of frames (``stack-*``), slices excited together (``bands``), a
pattern without partial Fourier (``full``), and series from file to file (``series``,
``joint-*``).

    python bench/card_epi.py --what field --case lam3d
    python bench/card_epi.py --all --device cpu --small

A process each.  ms, and the memory of the whole card at the end beside what the call
adds.  ``--free`` leaves so many GiB.  ``--places`` is for ``field``.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path[:0] = [str(pathlib.Path(__file__).parents[1] / p) for p in ("src/tests",)]
import mrlang as mr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, MULTIBAND, lattice, leave_free, scene, timed  # noqa: E402

LARGE = ("col32", "lam3d", "caipi2mm", "hcp", "mb1mm")
STACKED = {"hcp": 20, "lam3d": 4}
RUNS = [
    *[(w, c) for w in ("field", "field-cg", "field-segments") for c in LARGE],
    *[(f"stack-{s}", c) for s in ("cg", "l1", "tv") for c in STACKED],
    *[("bands", c) for c in MULTIBAND],
    ("full", "lam3d"),
    *[(w, "mb1mm") for w in ("series", "joint-llr", "joint-tv")],
    ("joint-llr", "hcp"),
]
SPACING = {
    "hcp": 5.8e-4,
    "mb1mm": 6e-4,
    "caipi2mm": 5e-4,
    "lam3d": 8e-4,
    "col32": 3.7e-4,
}


def error(x, want):
    return float(f"{float((x.cpu() - want.cpu()).norm() / want.norm()):.1e}")


def with_field(A, shape, case, ry, device, **how):
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    bump = torch.exp(-6 * ((x - 0.3) ** 2 + (y + 0.5) ** 2))
    f = 120 * bump * (1 - 0.3 * z) - 40 * y + 20 * x * z
    times = SPACING[case] * (torch.arange(shape[1]) - shape[1] // 2) / ry
    return mr.FieldCorrected(A, f.to(device), times[:, None], **how)


def run(what, case, device, repeats, small, places):
    shape, ry, rz, pf = CASES[case]
    if small:
        shape = (shape[0], shape[1] // 5 // 12 * 12, 32)
    maps, image = scene(shape, 12)
    m = lattice(shape, ry, rz, 1.0 if what == "full" else pf)
    mask = m[:, :, None].float()
    host = mr.Sense(maps, mask=mask)
    A = mr.Sense(maps.to(device), mask=mask.to(device))
    x = image.to(device)
    if what in ("field", "field-cg", "field-segments"):
        how = {"segments": 15} if what == "field-segments" else {}
        want = with_field(host, shape, case, ry, "cpu").N(image)
        A = with_field(A, shape, case, ry, device, **how)
        if places and not how:
            A.own.at_once = min(places, shape[2])
        out = {} if how else {"places": A.own.at_once, "lines": len(A.own.lines)}
        if what == "field-cg":
            b = A.H(A(x))
            return out | timed(
                lambda: mr.cg(A.N, b, lam=1e-3, iters=10), device, repeats
            )
        out |= timed(lambda: A.N(x), device, repeats)
        return out | {"error": error(A.N(x), want)}
    if what.startswith("stack"):
        frames = 2 if small else STACKED[case]
        b = A.H(A(x))
        b = torch.stack([b * (1 + 0.1 * i) for i in range(frames)])
        w = 1e-3 * float(b.abs().max())
        L1, TV = mr.priors.L1(w), mr.priors.TotalVariation((-3, -2, -1), w)
        solve = {
            "stack-cg": lambda: mr.cg(A.N, b, lam=1e-3, iters=10),
            "stack-l1": lambda: mr.fista(A.N, b, L1, step=0.9, iters=10),
            "stack-tv": lambda: mr.admm(A.N, b, TV, iters=4, cg_iters=5),
        }[what]
        out = timed(solve, device, repeats)
        return {"frames": frames, "ms_a_frame": out["ms"] / frames, **out}
    if what == "full":
        out = timed(lambda: A.N(x), device, repeats)
        plan = A.N.plan(device.type)[:300]
        return {**out, "error": error(A.N(x), host.N(image)), "plan": plan}
    if what == "bands":
        N = slices_together(maps.to(device), shape, m.to(device), device)
        want = slices_together(maps, shape, m, torch.device("cpu"))(image)
        out = timed(lambda: N(x), device, repeats)
        plan = N.plan(device.type)[:300]
        return {**out, "error": error(N(x), want), "plan": plan}
    return series(what, A, host, image, device, small)


def slices_together(maps, shape, m, device):
    """The normal operator of multiband SENSE (bench/multiband.py)."""
    count, ny, nx = shape
    part = m.int().argmax(0)
    band = torch.arange(count, device=device) - count // 2
    turns = band[:, None] * (part - count // 2) / count
    row = m.any(0).float().expand(count, ny)
    row = torch.polar(row, -2 * torch.pi * turns)[None, :, :, None]
    C = mr.Coils(maps, shape)
    M = mr.Mix(row.expand(1, count, ny, nx), C.oshape, axis=1)
    return (M @ mr.FFT(C.oshape, axes=(2, 3)) @ C).N


def series(what, A, host, image, device, small):
    """From a file to a file.  The system may have the file in its memory."""
    frames = 6 if small else 100
    y = host(image)
    g, noise = torch.Generator().manual_seed(0), 0.05 * y.abs().max()
    with tempfile.TemporaryDirectory() as folder:
        name = f"{folder}/y.npy"
        kept = np.lib.format.open_memmap(name, "w+", "c8", (frames, *y.shape))
        for i in range(frames):
            some = torch.randn(y.shape, dtype=y.dtype, generator=g) * (y != 0)
            kept[i] = (y * (1 + 0.1 * (i % 7)) + noise * some).numpy()
        kept.flush()
        del kept
        y = np.load(name, mmap_mode="r")
        w = 1e-3 * float(host.H(host(image)).abs().max())

        def go(device, A):
            out = f"{folder}/{device.type}.npy"
            if what == "series":

                def solve(b):
                    return mr.cg(A.N, b, lam=1e-3, iters=10)

                return mr.series(solve, y, out, prepare=A.H, device=device)
            low = what == "joint-llr"
            prior = mr.priors.LocallyLowRank((-3, -2, -1), w)
            prior = prior if low else mr.priors.TotalVariation(0, w)
            how = {"step": 0.9} if low else {"cg_iters": 5}
            how |= {"iters": 10, "device": device, "scratch": folder}

            def prepare(frame):
                return A.H(frame.to(device))

            return mr.joint_series(A.N, y, prior, out, prepare=prepare, **how)

        t = time.perf_counter()
        x = go(device, A)
        took = time.perf_counter() - t
        out = {"frames": frames, "ms_a_frame": round(1e3 * took / frames, 1)}
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            out["card_MiB"] = round((total - free) / 2**20)
            out["added_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
            want = go(torch.device("cpu"), host)
            size = np.linalg.norm(want.ravel())
            out["error"] = float(f"{np.linalg.norm((x - want).ravel()) / size:.1e}")
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--what", choices=sorted({w for w, _ in RUNS}))
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--free", type=float)
    parser.add_argument("--places", type=int)
    parser.add_argument("--small", action="store_true", help="to try the script")
    parser.add_argument("--all", action="store_true")
    a = parser.parse_args()
    if a.all:
        for what, case in RUNS:
            command = [sys.executable, __file__, "--what", what, "--case", case]
            command += ["--device", a.device, "--repeats", str(a.repeats)]
            command += ["--small"] if a.small else []
            command += ["--free", str(a.free)] if a.free else []
            done = subprocess.run(command, capture_output=True, text=True)
            row = {"what": what, "case": case, "failed": done.stderr[-300:]}
            print(done.stdout.strip() or json.dumps(row), flush=True)
        return
    device = torch.device(a.device)
    if a.free:
        leave_free(a.free)
    out = run(a.what, a.case, device, a.repeats, a.small, a.places)
    print(json.dumps({"what": a.what, "case": a.case, "free": a.free, **out}))


if __name__ == "__main__":
    main()
