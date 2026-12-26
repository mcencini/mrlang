"""One large EPI image from the samples on ramps to the solve, a process a step: ramps,
partial Fourier by a known phase, a field map, 12 coils.

    python bench/epi_whole.py --step cg-field [--free 8]
    python bench/epi_whole.py --all --device cpu --small

``ramps``: the readouts onto the grid.  ``start``: the coils' samples to the solve's
right-hand side.  ``cg``, ``tv``: ten iterations, or five of ADMM with two of CG each;
``normal``: one ``A^H A``; ``series``: eight frames on the full grid in host memory to
images there, ten iterations each, ms a frame; ``-field`` with the field map.
``part-*``: what ``A^H A`` with a field map does for all places along the readout in
turn: the matrices made, the maps brought, a product to the lines, their fold, the way
back.
"""

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("bench", "src/tests", "tools")]

import card_echoes  # noqa: E402
import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, leave_free, on_ramps, scene, timed  # noqa: E402
from mrlang import _line_times  # noqa: E402
from protocols import SPACING, field_map  # noqa: E402

PARTS = ("matrices", "maps", "to-lines", "fold", "from-lines")
STEPS = (
    "ramps",
    *(
        f"{s}{f}"
        for s in ("start", "normal", "cg", "tv", "series")
        for f in ("", "-field")
    ),
    *(f"part-{p}" for p in PARTS),
)


def part(name, own, x):
    """All places, a few at a time as in a product, by one of its steps alone."""
    at, count = next(own.places())
    maps, G = own.room(count, own.device)
    own.bring(at, maps)
    own.matrices(at, count, G)
    some = x.narrow(-1, at, count).permute(2, 0, 1).contiguous()
    v = _line_times._to_lines(maps, G, some)
    do = {
        "matrices": lambda at, n: own.matrices(at, n, G[:n]),
        "maps": lambda at, n: own.bring(at, maps[:n]),
        "to-lines": lambda at, n: _line_times._to_lines(maps[:n], G[:n], some[:n]),
        "fold": lambda at, n: own.there_and_back(v[:n]),
        "from-lines": lambda at, n: _line_times._from_lines(maps[:n], G[:n], v[:n]),
    }[name]
    return lambda: [do(at, n) for at, n in own.places()]


def run(step, case, device, repeats, small, ramps=False):
    shape, ry, rz, pf = CASES[case]
    if small:
        shape = (shape[0] // 4, shape[1] // 5 // 12 * 12, 32)
    maps, image = (v.to(device) for v in scene(shape, 12))
    m = lattice(shape, ry, rz, pf)
    if step == "ramps":
        n, lines = shape[-1], int(m.sum())
        taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.4, 2 * n))
        grid = (torch.arange(n) - n // 2) / n
        y = torch.randn(12, lines, 2 * n, dtype=torch.complex64, device=device)
        R = mr.RampResampling(taken.to(device), grid.to(device), n, y.shape)
        out = timed(lambda: R(y), device, repeats)
        want = y[:1] @ R.matrix.to(device).T
        return out | {"error": float((R(y)[:1] - want).norm() / want.norm())}
    # A phase known from the centre of k-space makes the image real.
    turns = torch.linspace(-1, 1, shape[1], device=device)[:, None] * 0.7
    phase = torch.polar(torch.ones(shape, device=device), turns.expand(shape))
    A = mr.Sense(maps, mask=m[:, :, None].float().to(device), phase=phase)
    if step.endswith("-field") or step.startswith("part-"):
        steps = (torch.arange(shape[1]) - shape[1] // 2) / ry
        times = SPACING[case] * steps[:, None]
        if step.startswith("part-"):
            phase = None
            A = mr.Sense(maps, mask=m[:, :, None].float().to(device))
        A = mr.FieldCorrected(A, field_map(shape).to(device), times)
    if step.startswith("part-"):
        out = {"places": A.own.at_once, "lines": len(A.own.lines)}
        return out | timed(part(step[5:], A.own, image), device, repeats)
    if ramps:
        A = on_ramps(A, device)
    x = image if phase is None else image.real.to(torch.complex64)
    what = step.removesuffix("-field")
    N = A.N
    if what == "start":
        y = A(x)
        return timed(lambda: A.H(y), device, repeats)
    if what == "normal":
        return timed(lambda: N(x), device, repeats)
    if what == "series":
        frames, y = 2 if small else 8, A(x).cpu()
        given = y[None].expand(frames, *y.shape)
        images = torch.empty((frames, *shape), dtype=torch.complex64)

        def solve():
            solved = lambda b: mr.cg(N, b, lam=1e-3, iters=10, tol=0.0)  # noqa: E731
            mr.series(solved, given, images, prepare=A.H, device=device)

        out = timed(solve, device, min(repeats, 3))
        off = float((images[-1].to(x) - x).norm() / x.norm())
        return out | {"ms": round(out["ms"] / frames, 2), "error": float(f"{off:.2e}")}
    b = N(x)
    if what == "cg":
        solve = lambda: mr.cg(N, b, lam=1e-3, iters=10, tol=0.0)  # noqa: E731
    else:
        tv = mr.priors.TotalVariation((-3, -2, -1), 1e-3 * float(b.abs().max()))
        solve = lambda: mr.admm(N, b, tv, iters=5, cg_iters=2)  # noqa: E731
    out = timed(solve, device, repeats)
    return out | {"error": float(f"{float((solve() - x).norm() / x.norm()):.2e}")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=STEPS)
    parser.add_argument("--case", choices=CASES, default="col32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--free", type=float, help="GiB of the card left free")
    parser.add_argument(
        "--echoes", nargs=2, metavar=("WAY", "DIR"), help="of bench/card_echoes.py"
    )
    parser.add_argument("--ramps", action="store_true", help="the solve's samples too")
    parser.add_argument("--small", action="store_true", help="to try the script")
    parser.add_argument("--all", action="store_true")
    a = parser.parse_args()
    if a.all:
        for step in STEPS:
            command = [sys.executable, __file__, "--step", step, "--case", a.case]
            command += ["--device", a.device, "--repeats", str(a.repeats)]
            command += ["--small"] if a.small else []
            command += ["--free", str(a.free)] if a.free else []
            done = subprocess.run(command, capture_output=True, text=True)
            row = {"step": step, "failed": done.stderr[-300:]}
            print(done.stdout.strip() or json.dumps(row), flush=True)
        return
    device = torch.device(a.device)
    if a.free:
        leave_free(a.free)
    if a.echoes:
        card_echoes.beside(*a.echoes)
    out = run(a.step, a.case, device, a.repeats, a.small, a.ramps)
    print(
        json.dumps(
            {"step": a.step, "case": a.case, "free": a.free, "ramps": a.ramps, **out}
        )
    )


if __name__ == "__main__":
    main()
