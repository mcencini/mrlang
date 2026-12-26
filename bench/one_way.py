"""One way of a regular EPI encoding on a card, samples to image or image to samples:
what GRAPPA, exact SENSE and a solve's right-hand side are.

    python bench/one_way.py --way back --case col32 [--slab 12] [--profile]

``--listed``: samples as the acquired lines alone, not on the grid.  ``--slab``:
coils a call of the kernel gets, else as mrlang plans.  ``--profile``: also the time
of every launch, by the name of its kernel.
"""

import argparse
import contextlib
import ctypes
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/tests")]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, scene, timed, way  # noqa: E402
from mrlang import _runtime  # noqa: E402


def launches(call):
    """Name, times launched and us of every kernel in one call, the longest first."""
    from torch.profiler import ProfilerActivity, profile

    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as seen:
        call()
        torch.cuda.synchronize()
    rows = [
        (e.key[:60], e.count, round(e.self_device_time_total, 1))
        for e in seen.key_averages()
        if e.self_device_time_total > 0
    ]
    return sorted(rows, key=lambda r: -r[2])


def by_hand(back, maps, mask, x):
    """The same by PyTorch's transforms, a coil at a time."""
    axes, out = (-3, -2, -1), 0 if back else []
    for c, m in enumerate(maps):
        y = torch.fft.ifftshift(mask * x[c] if back else m * x, axes)
        y = (torch.fft.ifftn if back else torch.fft.fftn)(y, dim=axes, norm="ortho")
        y = torch.fft.fftshift(y, axes)
        out = out + m.conj() * y if back else [*out, mask * y]
    return out if back else torch.stack(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--way", choices=("back", "there", "grappa"), default="back")
    parser.add_argument("--case", choices=CASES, default="col32")
    parser.add_argument("--slab", type=int)
    parser.add_argument("--beside", help="a library asked before the installed ones")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--listed", action="store_true")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--profile", action="store_true")
    a = parser.parse_args()
    device = torch.device(a.device)
    if a.beside:
        _runtime._libraries("cuda", False).insert(0, ctypes.CDLL(a.beside))
    row = {
        "way": a.way,
        "case": a.case,
        "listed": a.listed,
        "slab": a.slab,
        "beside": a.beside,
    }
    held = mr.memory(slab=a.slab) if a.slab else contextlib.nullcontext()
    with held:
        if a.way == "grappa":
            row |= way("grappa", a.case, 12, device, a.repeats)
        else:
            shape, ry, rz, pf = CASES[a.case]
            maps, x = (v.to(device) for v in scene(shape, 12))
            mask = lattice(shape, ry, rz, pf)[:, :, None].float().to(device)
            at = mask[:, :, 0].nonzero()
            A = mr.Sense(maps, mask=mask)
            if a.listed:  # the acquired lines alone
                A = mr.Sense(maps, positions=at)
            if a.way == "back":
                A, x = A.H, A(x)
            row |= timed(lambda: A(x), device, a.repeats)
            row["plan"] = str(A.plan(device.type))[:400]
            got, given = A(x), x
            if a.listed and a.way == "back":
                grid = torch.zeros(maps.shape, dtype=x.dtype, device=device)
                grid[:, at[:, 0], at[:, 1]] = x
                x = grid
            want = by_hand(a.way == "back", maps, mask, x)
            if a.listed and a.way == "there":
                want = want[:, at[:, 0], at[:, 1]]
            row["error"] = float((got - want).norm() / want.norm())
            if a.profile:
                row["launches"] = launches(lambda: A(given))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
