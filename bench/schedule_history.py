"""Replay three historical planner regressions without launching a card.

PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.schedule_history

The CPU decision and the three-axis structural probe are separate. The
latter enables tables in compose.h, without claiming device eligibility,
register allocation, spills, shared memory usage or an executed Keeper.
"""

import ctypes
import json
import math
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
    "listed_without_tables",
    "uncompiled_without_tables",
    "restored_without_tables",
    "listed_with_tables",
    "uncompiled_with_tables",
    "restored_with_tables",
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
        ctypes.POINTER(ctypes.c_char),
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
    name = ctypes.create_string_buffer(2048)
    status = inspect(words, n, out, len(out), name, len(name))
    if status:
        raise RuntimeError(f"native planner probe failed ({status})")
    return dict(zip(FIELDS, out, strict=True), name=name.value.decode())


def reference_routes(trace, name, prefix):
    """Match only the same factorization and pass sequence, before CPU suffixes."""
    target = prefix + name
    return [
        candidate["name"]
        for candidate in trace["candidates"]
        if candidate["name"].partition(" / ")[0] == target
    ]


def _execute(short, trace, x, want):
    """Bind the named route itself. Avoid rerunning automatic selection."""
    from mrlang import _composed

    errors = {}
    for candidate in trace["candidates"]:
        if candidate["state"] != "eligible":
            continue
        name = candidate["name"]
        if name in errors:
            raise ValueError(f"duplicate eligible route {name}")
        if name == _composed.PARTS:
            parts = _composed.kernels_of(short, x.device)
            if parts is None:
                raise RuntimeError("no kernels for the parts")
            got = parts(x)
        else:
            plan = _composed._way_of(short, x.device, name)
            if isinstance(plan, str):
                raise RuntimeError(f"cannot restore {name}: {plan}")
            for key, actual in (
                ("moved_bytes", plan.moved),
                ("work_bytes", 8 * plan.work),
                ("launches", plan.launches),
            ):
                if candidate[key] != actual:
                    raise RuntimeError(f"{name}: {key} changed on replay")
            got = plan._apply_native(x)
        error = float((got - want).norm() / want.norm())
        if not math.isfinite(error) or error >= 1e-5:
            raise RuntimeError(f"{name}: relative error {error}")
        errors[name] = error
    if trace["selected"] not in errors:
        raise RuntimeError("missing selected CPU route")
    return errors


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
        row["reference_routes"] = reference_routes(
            row["cpu"],
            row["structural"]["name"],
            "short: " if short is not normal else "",
        )
        row["route_errors"] = _execute(short, row["cpu"], x, want)
        yield row


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for record in replay(build(tmp)):
            print(json.dumps(record, allow_nan=False))
