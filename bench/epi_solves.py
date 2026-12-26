"""Whole reconstructions of the large EPI protocols (bench/protocols.py): field map,
known phase and a prior in one solve, and what of its time and memory is the encoding's.

    python bench/epi_solves.py                          # all, a process each
    python bench/epi_solves.py --case col32 --prior tv --images 4

``--images``: the budget of ``mr.memory``, in images of the solve beside the caller's
arrays; without it as much as there is.  ``normal`` is what the products with ``A^H A``
of a solve take one by one, ``rest`` everything else (the prior, the vectors, the sums).
A second row for every solve has no field map.  Without a prior a solve takes a few
places along the readout through all its iterations: the products one by one are then
more than the solve.  ``--way``: how the field map is applied.
"""

import argparse
import contextlib
import json
import pathlib
import subprocess
import sys

sys.path[:0] = [
    str(pathlib.Path(__file__).parents[1] / p) for p in ("bench", "src/tests", "tools")
]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, on_ramps, scene  # noqa: E402
from mrlang import _line_times  # noqa: E402
from protocols import SPACING, field_map, measured  # noqa: E402

PRIORS = "l2", "wavelet", "tv", "llr"
ITERS = {"l2": 10, "wavelet": 10, "tv": 5, "llr": 10}
FRAMES = {"col32": 4, "caipi2mm": 16, "mb1mm": 32}


def run(case, prior, field, images, seconds, ramps=False):
    shape, ry, rz, pf = CASES[case]
    maps, image = scene(shape, 12)
    mask = lattice(shape, ry, rz, pf)[:, :, None].float()
    if prior == "llr":  # frames that differ in a few components
        t = torch.linspace(0, 1, FRAMES[case])[:, None, None, None]
        image = image * (1 + 0.1 * torch.sin(9 * t))
    phase = torch.ones(shape, dtype=torch.complex64)
    A = mr.Sense(maps, tuple(image.shape), mask=mask, phase=phase)
    if field:
        steps = (torch.arange(shape[1]) - shape[1] // 2) / ry
        times = SPACING[case] * steps[:, None]
        A = mr.FieldCorrected(A, field_map(shape), times)
    if ramps:
        A = on_ramps(A)
    b, N, iters = A.H(A(image)), A.N, ITERS[prior]
    w, step = 1e-3 * float(b.abs().max()), 1 / float(mr.max_eig(N, b))
    size, products = b.numel() * b.element_size(), iters
    P = mr.priors
    if prior == "l2":
        products = iters + 0
        solve = lambda: mr.cg(N, b, lam=1e-3, iters=iters)  # noqa: E731
    elif prior == "tv":
        tv = P.TotalVariation((-3, -2, -1), w)
        products = 2 * iters
        solve = lambda: mr.admm(N, b, tv, iters=iters, cg_iters=2)  # noqa: E731
    else:
        axes = (-3, -2, -1)
        g = P.Wavelet(axes, w)
        if prior == "llr":
            g = P.LocallyLowRank(axes, w, block=(4, 8, 8))
        solve = lambda: mr.fista(N, b, g, step=step, iters=iters)  # noqa: E731
    memory = contextlib.nullcontext()
    if images:
        memory = mr.memory(budget=int(images * size))
    row = {"case": case, "prior": prior, "field": field, "images": images}
    row |= {"ramps": True} if ramps else {}
    with memory:
        _, one, row["normal MiB"] = measured(lambda: N(b), seconds / 3)
        x, row["ms"], row["MiB"] = measured(solve, seconds)
    encoding = round(one * products, 1)
    row |= {"normal ms": encoding, "rest ms": round(row["ms"] - encoding, 1)}
    row |= {"image MiB": round(size / 2**20, 1), "norm": round(float(x.norm()), 3)}
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=FRAMES)
    parser.add_argument("--prior", choices=PRIORS)
    parser.add_argument("--field", type=int, choices=(0, 1))
    parser.add_argument("--images", type=float)
    parser.add_argument("--seconds", type=float, default=8)
    # A field map by transforms along the train, two tables, or matrices as they stand.
    parser.add_argument("--way", choices=("train", "tables", "matrices"))
    parser.add_argument("--ramps", action="store_true", help="samples on ramps")
    a = parser.parse_args()
    if a.way == "matrices":
        _line_times.Lines.compiled = lambda self: False
    if a.way:
        _line_times.WAY = "train" if a.way == "train" else "tables"
    if a.case and a.prior and a.field is not None:
        print(json.dumps(run(a.case, a.prior, a.field, a.images, a.seconds, a.ramps)))
        return
    for case in [a.case] if a.case else FRAMES:
        for prior in [a.prior] if a.prior else PRIORS:
            for field in (1, 0) if a.field is None else (a.field,):
                for images in (None, 4) if a.images is None else (a.images,):
                    how = ["--case", case, "--prior", prior, "--field", str(field)]
                    how += ["--seconds", str(a.seconds)]
                    how += ["--images", str(images)] if images else []
                    how += ["--way", a.way] if a.way else []
                    how += ["--ramps"] if a.ramps else []
                    done = subprocess.run(
                        [sys.executable, __file__, *how], capture_output=True, text=True
                    )
                    print(done.stdout.strip() or done.stderr[-300:], flush=True)


if __name__ == "__main__":
    main()
