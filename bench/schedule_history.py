"""Replay three historical planner regressions without launching a card.

PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.schedule_history

The CPU decision and the three-axis structural probe are separate. The
latter enables tables in compose.h, without claiming device eligibility,
register allocation, spills, shared memory usage or an executed Keeper.
"""

import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

from bench.schedule_cpu_routes import _reference

FIELDS = (
    "parts",
    "plane_groups",
    "passes",
    "squares",
    "real_weights",
    "rounds",
    "table_loads",
    "moved_bytes",
    "largest_group",
)


def build(directory):
    source = Path(__file__).with_suffix(".cpp")
    output = Path(directory) / "history.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            str(source.parents[1] / "runtime"),
            str(source),
            "-o",
            str(output),
        ],
        check=True,
    )
    inspect = ctypes.CDLL(str(output)).inspect_plan
    inspect.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
    ]
    inspect.restype = ctypes.c_int
    return inspect


def inspect_factors(inspect, op, device):
    from mrlang import _composed

    records = _composed._told_of(op, device)
    if isinstance(records, str):
        raise RuntimeError(records)
    # Keep records alive through the call, including any index tables.
    _, words, n, _held = records
    if len(words) != n.value * 44:
        raise RuntimeError("unexpected Factor ABI")
    out = (ctypes.c_int64 * len(FIELDS))()
    status = inspect(words, n, out, len(out))
    if status:
        raise RuntimeError(f"native planner probe failed ({status})")
    return dict(zip(FIELDS, out, strict=True))


def replay(inspect):
    import mrlang as mr
    import torch
    from mrlang import _composed, _lattice

    device = torch.device("cpu")
    g = torch.Generator().manual_seed(412)
    grid = (16, 16, 16)
    maps = torch.randn(8, *grid, dtype=torch.complex64, generator=g)
    x = torch.randn(*grid, dtype=maps.dtype, generator=g)
    pf = torch.zeros(16, 16, 1)
    pf[::2, :12:2] = 1
    masks = {"volume": torch.rand(grid, generator=g), "partial": pf}
    for axis in range(3):
        shape = list(grid)
        shape[axis] = 1
        masks[f"readout{axis}"] = torch.rand(shape, generator=g)
    for name, mask in masks.items():
        a = mr.Sense(maps, mask=mask)
        normal = a.N
        short = _lattice.stand_in(normal, device)
        row = dict(
            case=name,
            cpu=_composed.told(normal, device),
            structural=inspect_factors(inspect, short, device),
        )
        if name == "volume":
            # Same values in different storage cannot use the square shortcut.
            other = mr.Sense(maps, mask=mask.clone())
            row["distinct"] = inspect_factors(inspect, other.H @ a, device)
        if name == "partial":
            row["before_fold"] = inspect_factors(inspect, normal, device)
        want = _reference("normal", maps.cdouble(), mask.double(), x.cdouble())
        got = normal(x)
        row["relative_error"] = float((got - want).norm() / want.norm())
        yield row


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for record in replay(build(tmp)):
            print(json.dumps(record, allow_nan=False))
