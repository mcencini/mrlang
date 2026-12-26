"""Echo planar imaging with a field map and something beside one image: frames with
other lines, a basis over them, two sets of maps, maps kept as k-space kernels.

    python bench/epi_beside.py [--device cuda] [--shape 16 128 128] [--coils 8] [CASE]

Milliseconds of ``A^H A`` and of 10 steps of conjugate gradients, the MiB that each
adds to what is there, and how the encoding is written.  Every case
has a process of its own.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tools"))

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from patterns import lattice  # noqa: E402

CASES = "one", "frames", "echoes", "basis", "repeated", "sets", "sets-basis", "kernels"
# "long": every second line, one shot, three quarters of the plane.


def encoding(case, coils, shape, device, frames=6, images=4):
    """The operator with its field map; ``repeated``: a basis over frames that all have
    the same lines."""
    torch.manual_seed(0)
    nz, ny, nx = shape
    mask = lattice(shape, *((2, 2, 0.75) if case == "long" else (3, 2, 1.0))).float()
    mask = mask if mask.dim() == 3 else mask[..., None]

    def shifted(i):
        moved = mask.roll(i, 1).clone()
        moved[:, :i] = 0
        return moved

    masks = torch.stack([shifted(i % 2 * (case != "repeated")) for i in range(frames)])
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in (ny, nx)), indexing="ij")
    field = (60 * x + 40 * y**2).expand(shape)
    field = field + 20 * torch.linspace(-1, 1, nz)[:, None, None]
    times = (torch.arange(ny)[:, None] - ny // 2) * 25e-3 / ny
    if case == "echoes":
        times = times + 30e-3 * torch.arange(frames).view(-1, 1, 1, 1)
    basis = torch.linalg.qr(torch.randn(frames, images))[0].T.contiguous()
    how = {"mask": mask.to(device)}
    sets = (2,) if case.startswith("sets") else ()
    if sets:
        how["sets"] = True
    if case in ("frames", "echoes"):
        how |= {"image_shape": (frames, *shape), "mask": masks.to(device)}
    if "basis" in case or case == "repeated":
        how |= {"mask": masks.to(device), "basis": basis.to(device)}
    if case == "kernels":
        maps = torch.randn(coils, 8, 24, 24, dtype=torch.complex64).to(device)
        how |= {"image_shape": shape, "kernels": True}
    else:
        # Made on the processor, so that both kinds of device get the same.
        maps = torch.randn(*sets, coils, *shape, dtype=torch.complex64).to(device)
    return mr.FieldCorrected(mr.Sense(maps, **how), field.to(device), times.to(device))


def resident(which: str) -> float:
    lines = pathlib.Path("/proc/self/status").read_text().splitlines()
    return next(int(s.split()[1]) for s in lines if s.startswith(which)) / 1024


def timed(run, device, times=5):
    """Milliseconds, and the MiB that one more call takes."""
    card = device == "cuda"
    wait = torch.cuda.synchronize if card else lambda: None
    run(), wait()
    if card:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    else:
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        before = resident("VmRSS")
    run(), wait()
    if card:
        peak = (torch.cuda.max_memory_allocated() - before) / 2**20
    else:
        peak = resident("VmHWM") - before
    took = []
    for _ in range(times):
        start = time.perf_counter()
        run(), wait()
        took.append(1e3 * (time.perf_counter() - start))
    return round(sorted(took)[times // 2], 2), round(peak, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="*", default=CASES)
    p.add_argument("--device", default="cpu")
    p.add_argument("--shape", type=int, nargs=3, default=(16, 128, 128))
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--check", action="store_true", help="against the processor")
    p.add_argument(
        "--kernels", help="a library that is asked before the installed ones"
    )
    p.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not a.one:
        for case in a.cases:
            given = ["--device", a.device, "--coils", a.coils, "--shape", *a.shape]
            given += ["--check"] * a.check + ["--kernels", a.kernels] * bool(a.kernels)
            command = [sys.executable, __file__, case, "--one", *map(str, given)]
            if subprocess.run(command).returncode:
                print(json.dumps({"case": case, "failed": True}), flush=True)
        return
    (case,) = a.cases
    if a.kernels:
        import ctypes

        from mrlang import _runtime

        installed = _runtime._libraries("cuda", False)  # and what they all call
        installed.insert(0, ctypes.CDLL(str(pathlib.Path(a.kernels).resolve())))
    A = encoding(case, a.coils, tuple(a.shape), a.device)
    N = A.N
    x = torch.randn(N.ishape, dtype=torch.complex64, device=a.device)
    normal, added = timed(lambda: N(x), a.device)
    solve, held = timed(lambda: mr.cg(N, x, lam=0.1, iters=10), a.device, 3)
    row = {"case": case, "shape": a.shape, "coils": a.coils, "device": a.device}
    row |= {"as": type(A).__name__, "normal_ms": normal, "normal_mib": added}
    row |= {"cg10_ms": solve, "cg10_mib": held}
    if a.check:
        want = encoding(case, a.coils, tuple(a.shape), "cpu").N(x.cpu())
        row["error"] = float(f"{float((N(x).cpu() - want).norm() / want.norm()):.1e}")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
