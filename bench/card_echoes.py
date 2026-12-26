"""Shapes of the kernel for echo trains with a field map (LowerEchoes.cpp), on a card.

    python bench/card_echoes.py --build DIR           # needs the compiler, not a card
    python bench/card_echoes.py --one 4x8-96 --kernels DIR [--case col32]

``--one`` times ``A^H A``, ``A`` and ``A^H`` of a protocol (src/tests/bench_epi.py) with
the library that ``--build`` made for this shape, and compares with the exact matrices.
"""

import argparse
import ctypes
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("src", "bench", "src/tests", "tools")]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from mrlang import _line_times, _runtime  # noqa: E402

try:
    from mrlang._linop import RealPairs  # noqa: E402
except ImportError:  # code of an earlier round, timed beside this
    RealPairs = None

#: The pass's options, and half the lines of a run (``-10``: runs of 10, not 8).
WAYS = {
    "3x8-80": ("coils=3 places=8 registers=80", 4),
    "3x8-104-10": ("coils=3 places=8 registers=104", 5),
    "4x8-112-10": ("coils=4 places=8 registers=112", 5),
    "4x8-128-10": ("coils=4 places=8 registers=128", 5),
    "6x8-168-10": ("coils=6 places=8 registers=168", 5),
    "6x8-208-10": ("coils=6 places=8 registers=208", 5),
    "6x8-168": ("coils=6 places=8 registers=168", 4),
}


def build(out):
    import build_kernels
    from mrlang import _compile

    first = list(_compile._CUDA[0])
    at = first.index("--mri-lower-echoes")
    for name, (how, half) in WAYS.items():
        _compile._CUDA[0][at] = f"--mri-lower-echoes={how}"
        folder = out / f"echoes-{name}"
        folder.mkdir(parents=True, exist_ok=True)
        pairs = [RealPairs((2, 2, 2), p) for p in (None, torch.ones(2, 2, 2) + 0j)]
        forms = build_kernels.echoes(half) + [f for R in pairs for f in (R, R.H)]
        forms = build_kernels.both_parities(forms)
        build_kernels.build("kernels", "cuda", forms, folder, _compile.host_target())
    _compile._CUDA[0][:] = first


def beside(way, folder):
    """The library of a shape, asked before the installed ones."""
    _line_times.HALF = WAYS[way][1]
    path = pathlib.Path(folder).resolve() / f"echoes-{way}" / "kernels_cuda.so"
    _runtime._libraries("cuda", False).insert(0, ctypes.CDLL(str(path)))


def run(way, case, device, repeats):
    # Not above: they need numpy, which the machine that builds does not have.
    from bench_epi import CASES, lattice, scene, timed
    from protocols import SPACING, field_map

    shape, ry, rz, pf = CASES[case]
    maps, x = (v.to(device) for v in scene(shape, 12))
    mask = lattice(shape, ry, rz, pf)[:, :, None].float().to(device)
    times = SPACING[case] * (torch.arange(shape[1]) - shape[1] // 2) / ry
    field = field_map(shape).to(device)
    A = mr.FieldCorrected(mr.Sense(maps, mask=mask), field, times[:, None])
    N = A.own.in_one()
    row = {"case": case, "way": way}
    if N is None:
        return row | {"failed": "no kernel"}
    y = A(x)
    for name, op, v in ("normal", A.N, x), ("there", A, x), ("back", A.H, y):
        got = op(v)
        A.own._normal = ()  # by matrices
        off = op(v).sub_(got).norm() / got.norm()
        A.own._normal = (N,)
        del got
        row[name] = timed(lambda op=op, v=v: op(v), device, repeats)
        row[name]["error"] = float(f"{float(off):.1e}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", type=pathlib.Path)
    parser.add_argument("--one", choices=WAYS)
    parser.add_argument("--kernels", type=pathlib.Path, help="what --build made")
    parser.add_argument("--case", default="col32", help="of bench_epi.py")
    parser.add_argument("--repeats", type=int, default=20)
    a = parser.parse_args()
    if a.build:
        return build(a.build)
    if a.kernels:
        beside(a.one, a.kernels)
    print(json.dumps(run(a.one, a.case, torch.device("cuda"), a.repeats)), flush=True)


if __name__ == "__main__":
    main()
