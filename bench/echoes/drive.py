"""The shapes of ``echoes.cu`` beside ``mr.FieldCorrected``'s ``A^H A``, 32 x 432 x 496
and 12 coils: ms and the error against it.

    python bench/echoes/drive.py echoes.so
    python bench/echoes/drive.py --host    # a small image, threads for the card's

The library is built by .github/workflows/wheels.yml (``trial-kernels``)."""

import argparse
import ctypes
import json
import pathlib
import shutil
import statistics
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("bench", "src/tests", "tools")]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, scene  # noqa: E402
from protocols import SPACING, field_map  # noqa: E402

ARRAYS = "image", "maps", "field", "runs", "weight", "out"
COUNTS = "coils", "nz", "ny", "nx", "folds", "many"
#: Coils a thread, half a run, places along the readout a block.
WAYS = {448: 4, 444: 4, 4416: 4, 348: 4, 248: 4, 428: 2, 278: 7}


class Echoes(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ARRAYS),
        *((n, ctypes.c_int) for n in COUNTS),
        *((n, ctypes.c_float) for n in ("half", "ky", "kz")),
    ]


def runs(own, half):
    """Runs of ``2 half`` lines of one shot: the time, twice ky and twice kz of their
    centres, the squared weights of their lines, and the steps from line to line."""
    w, lines = own.weights.cpu().double(), own.lines.cpu()
    times, on = own.times.cpu().double(), w != 0
    spacing, first = own.nz // int(on[:, 0].sum()), on.int().argmax(0)
    size = w.amax(0) ** 2 / spacing / own.ny
    near = 1e-7 * float(times.abs().max())
    for p in range(1, 17):
        line, time_ = lines[p:] - lines[:-p], times[p:] - times[:-p]
        part = (first[p:] - first[:-p]) % spacing
        if bool((line == line[0]).all() and (part == part[0]).all()):
            if float((time_ - time_[0]).abs().max()) < near:
                break
    else:
        raise ValueError("no echo train")
    ky, dt, kz = int(line[0]), float(time_[0]), int(part[0])
    centres, weights, odd = [], [], 2 * half - 1
    for shot in range(p):
        mine = range(shot, len(lines), p)
        for a in range(0, len(mine), 2 * half):
            some = mine[a : a + 2 * half]
            i = some[0]
            twice = 2 * (int(lines[i]) - own.ny // 2) + odd * ky
            at = float(times[i]) + odd / 2 * dt, twice, 2 * int(first[i]) + odd * kz
            centres.append(at)
            size_of = [float(size[k]) for k in some]
            weights.append(size_of + [0.0] * (2 * half - len(some)))
    steps = dt / 2, ky, kz
    return torch.tensor(centres), torch.tensor(weights), spacing, steps


def on_host() -> str:
    import card_on_host

    out = pathlib.Path(tempfile.mkdtemp())
    (out / "cuda").mkdir()
    here = pathlib.Path(__file__).with_name("echoes.cu")
    for f in (here, ROOT / "runtime" / "cuda" / "levels.cuh"):
        shutil.copy(f, out / "cuda")
    card_on_host.RUNTIME = out
    return card_on_host.library("echoes", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", nargs="?")
    parser.add_argument("--host", action="store_true")
    a = parser.parse_args()
    shape, ry, rz, pf = CASES["col32"]
    if a.host:
        shape = 8, 48, 20
    device = torch.device("cpu" if a.host else "cuda")
    lib = on_host() if a.host else ctypes.CDLL(str(pathlib.Path(a.library).resolve()))
    lib.echoes.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    maps, x = (v.to(device) for v in scene(shape, 12))
    mask = lattice(shape, ry, rz, pf)[:, :, None].float().to(device)
    times = SPACING["col32"] * (torch.arange(shape[1]) - shape[1] // 2) / ry
    field = field_map(shape).to(device)
    A = mr.FieldCorrected(mr.Sense(maps, mask=mask), field, times[:, None])
    want, own, out = A.N(x), A.own, torch.empty_like(x)
    for way, half in WAYS.items():
        centres, weights, folds, steps = runs(own, half)
        centres, weights = centres.to(device), weights.to(device)
        arrays = x, maps, own.field, centres, weights, out
        given = Echoes(
            *(v.data_ptr() for v in arrays), 12, *shape, folds, len(centres), *steps
        )
        stream = None if a.host else torch.cuda.current_stream().cuda_stream
        out.fill_(float("nan"))
        took = []
        for _ in range(1 if a.host else 16):
            t = time.perf_counter()
            failed = lib.echoes(way, ctypes.byref(given), stream)
            if not a.host:
                torch.cuda.synchronize()
            took.append(time.perf_counter() - t)
        off = float((out - want).norm() / want.norm())
        row = {"way": way, "runs": len(centres), "failed": failed}
        row |= {"ms": round(1e3 * statistics.median(took[1:] or took), 3)}
        print(json.dumps(row | {"error": float(f"{off:.2e}")}), flush=True)


if __name__ == "__main__":
    main()
