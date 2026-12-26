"""Samples on the ramps of a readout gradient inside a solve, for the regular patterns
of the EPI protocols: a product with ``A^H A`` and ten steps of conjugate gradients.

    python bench/ramps.py [--device cuda] [--cases col32 ...] [--coils 12]

Each way in a process of its own: *grid*, the same samples on the grid; *lists*, the
ramps' matrix between lists of the acquired lines (``_lattice._between_lists``);
*kernel*, their convolution within the one line kernel (``_lattice._convolved``).
``MiB``: the peak beside the arrays that were there.  ``error``: of a product, against
the encoding and its adjoint one after the other; ``norm``, ``residual``: of the
solution.
``taken``: whether that kernel ran.
"""

import argparse
import json
import pathlib
import subprocess
import sys

sys.path[:0] = [
    str(pathlib.Path(__file__).parents[1] / p) for p in ("bench", "src/tests")
]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, on_ramps, scene, timed  # noqa: E402
from mrlang import _lattice  # noqa: E402

WAYS = "grid", "lists", "kernel"


def any_lines(mask):
    """As many lines at random, and all in the middle."""
    g = torch.Generator().manual_seed(0)
    some = torch.rand(mask.shape, generator=g) < mask.float().mean()
    z, y = (n // 2 for n in mask.shape)
    some[max(z - 3, 0) : z + 3, y - 12 : y + 12] = True
    return some


def run(case, way, coils, device, repeats, regular=True):
    shape, ry, rz, pf = CASES[case]
    maps, image = (t.to(device) for t in scene(shape, coils))
    mask = lattice(shape, ry, rz, pf)
    mask = (mask if regular else any_lines(mask))[:, :, None].float().to(device)
    A = mr.Sense(maps, mask=mask)
    E = A if way == "grid" else on_ramps(A, device)
    if way == "lists":
        _lattice._convolved = lambda *_: None
    N = E.N
    b = E.H(E(image))
    row = {"case": case, "way": way, "coils": coils, "device": device.type}
    ran = _lattice.stand_in(N, device)._factors()
    row["taken"] = way != "kernel" or any(f._name() == "ZeroFill" for f in ran)
    row["regular"] = regular
    for name, f in ("A.N", lambda: N(b)), ("10 CG", lambda: mr.cg(N, b, iters=10)):
        f()
        got = timed(f, device, repeats)
        row[f"{name} ms"], row[f"{name} MiB"] = got["ms"], got["added_MiB"]
    x = mr.cg(N, b, iters=10)
    if way != "grid":
        want = E.H(E(b))
        row["A.N error"] = float(f"{float((N(b) - want).norm() / want.norm()):.1e}")
    row["norm"] = round(float(x.norm()), 4)
    row["residual"] = float(f"{float((N(x) - b).norm() / b.norm()):.3e}")
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=WAYS)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--any", action="store_true", help="lines at random instead")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.one:
        run(
            a.cases[0], a.ways[0], a.coils, torch.device(a.device), a.repeats, not a.any
        )
        return
    for case in a.cases:
        for way in a.ways:
            given = ["--cases", case, "--ways", way, "--device", a.device, "--one"]
            given += ["--coils", str(a.coils), "--repeats", str(a.repeats)]
            given += ["--any"] * a.any
            if subprocess.run([sys.executable, __file__, *given]).returncode:
                print(
                    json.dumps({"case": case, "way": way, "failed": True}), flush=True
                )


if __name__ == "__main__":
    main()
