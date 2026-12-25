"""Every EPI protocol of pulserver-experiments (epi/cheap3d/cheap3d.py and
epi/cheap2d/cheap2d.py at ce0f063) reconstructed on the processor from synthetic data
of twelve virtual coils, and what the planner chose for each step.

    python bench/protocols.py                    # all, a process each
    python bench/protocols.py --case lam3d --way linear

``linear`` is the production solve of the protocols (least squares with an l2 term, by
conjugate gradients, the phase known where partial Fourier leaves lines out),
``wavelet`` their other one, ``grappa`` the textbook's, ``field`` and ``field_linear``
are ``normal`` and ``linear`` with a field map of about -60 to 100 Hz.  Times are the
best of the runs that fit in 20 s, and peaks what a call takes beside its input, after
a first call.
"""

import argparse
import ctypes
import json
import pathlib
import subprocess
import sys
import time

sys.path[:0] = [
    str(pathlib.Path(__file__).parents[1] / p) for p in ("bench", "src/tests", "tools")
]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, rss, rss_reset, scene  # noqa: E402
from series import made  # noqa: E402

WAYS = "adjoint", "normal", "linear", "wavelet", "tv", "grappa", "unfold"
WAYS += "field", "field_linear"
#: Seconds between two lines that follow each other in k-space.
SPACING = {
    "hcp": 5.8e-4,
    "mb1mm": 6e-4,
    "caipi2mm": 5e-4,
    "lam3d": 8e-4,
    "col32": 3.7e-4,
}
CPU = torch.device("cpu")


def measured(f, seconds=20):
    f()
    ctypes.CDLL(None).malloc_trim(0)
    rss_reset()
    before, spent = rss("VmRSS"), []
    while len(spent) < 2 or (sum(spent) < seconds and len(spent) < 30):
        t = time.perf_counter()
        out = f()
        spent.append(time.perf_counter() - t)
    return out, round(1e3 * min(spent), 1), round(rss("VmHWM") - before)


def field_map(shape):
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    bump = torch.exp(-6 * ((x - 0.3) ** 2 + (y + 0.5) ** 2))
    return 120 * bump * (1 - 0.3 * z) - 40 * y + 20 * x * z


def run(case, way):
    shape, ry, rz, pf = CASES[case]
    maps, image = scene(shape, 12)
    m = lattice(shape, ry, rz, pf)
    row = {"case": case, "way": way}
    if way == "grappa":
        calibrated, y, image = made(case, "slice" if shape[0] < 8 else "grappa")
        A = calibrated()
        x, row["ms"], row["MiB"] = measured(lambda: A(y))
        plan = A.plan()
    elif way == "unfold":
        A = mr.Sense(maps, mask=m[:, :, None].float())
        y = A(image)
        try:
            U = mr.SenseUnfolding(maps, m[:, :, None], 1e-3)
        except ValueError as e:
            return {**row, "refused": str(e)[:80]}
        x, row["ms"], row["MiB"] = measured(lambda: U(y))
        plan = U.plan()
    else:
        phase = torch.ones(shape, dtype=torch.complex64) if pf < 1 else None
        A = mr.Sense(maps, mask=m[:, :, None].float(), phase=phase)
        if way.startswith("field"):
            steps = (torch.arange(shape[1]) - shape[1] // 2) / ry
            times = SPACING[case] * steps[:, None]
            A = mr.FieldCorrected(A, field_map(shape), times)
            way = {"field": "normal"}.get(way, "linear")
        b = A.H(A(image))
        y = A(image)
        L = float(mr.max_eig(A.N, b)) if way in ("wavelet",) else None
        w = 1e-3 * float(b.abs().max())
        solve = {
            "adjoint": lambda: A.H(y),
            "normal": lambda: A.N(image),
            "linear": lambda: mr.cg(A.N, b, lam=1e-3, iters=10),
            "wavelet": lambda: mr.fista(
                A.N, b, mr.priors.Wavelet((0, 1, 2), w), step=1 / (L or 1), iters=10
            ),
            "tv": lambda: mr.admm(
                A.N, b, mr.priors.TotalVariation((0, 1, 2), w), iters=5, cg_iters=2
            ),
        }[way]
        x, row["ms"], row["MiB"] = measured(solve)
        plan = (A.H if way == "adjoint" else A.N).plan()
    if way not in ("adjoint", "normal"):
        row["error"] = round(float((x - image).norm() / image.norm()), 3)
    row["plan"] = [s.strip() for s in plan.splitlines() if s.strip()[:1].isdigit()]
    row["notes"] = [s.strip() for s in plan.splitlines() if "note:" in s]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--way", choices=WAYS)
    a = parser.parse_args()
    if a.case and a.way:
        print(json.dumps(run(a.case, a.way)))
        return
    for case in [a.case] if a.case else CASES:
        for way in [a.way] if a.way else WAYS:
            command = [sys.executable, __file__, "--case", case, "--way", way]
            done = subprocess.run(command, capture_output=True, text=True)
            print(done.stdout.strip() or done.stderr[-300:], flush=True)


if __name__ == "__main__":
    main()
