"""Measure fresh CPU solve regret after committing to a live normal plan."""

import argparse
import json
import resource
import statistics
import time
from functools import partial
from pathlib import Path

import torch

import mrlang as mr
from bench.schedule_cg_reuse import SHIFT, reference, relative
from bench.schedule_cpu_coverage import GRIDS, observe
from bench.schedule_cpu_routes import _reference
from bench.schedule_experiment import measure
from mrlang import _composed, _native, _runtime

STEPS = 8
CPU = torch.device("cpu")
REPEATS = 11
WARMUP = 2


def evaluate(index):
    shape = GRIDS[index]
    g = torch.Generator().manual_seed(151980 + index)
    maps = torch.randn(4, *shape, generator=g, dtype=torch.complex64)
    maps /= maps.norm(dim=0)
    mask = torch.rand(shape, generator=g)
    rhs = torch.randn(shape, generator=g, dtype=torch.complex64)
    data = torch.randn(maps.shape, generator=g, dtype=maps.dtype)

    def encoding():
        return mr.Sense(maps, mask=mask)

    def solve(op):
        return mr.cg(op, rhs, lam=SHIFT, iters=STEPS, tol=0.0)

    def validate_counts(n):
        info = _native.solves(rhs)[0]
        if (info.count, info.steps) != (n, n * STEPS):
            raise RuntimeError(f"expected {n} eight-step solves, got {info}")

    _native.solves(rhs)
    start = time.perf_counter_ns()
    auto = encoding().N
    row, finalists = observe(auto, CPU)
    planned = time.perf_counter_ns()
    y = solve(auto)
    first = time.perf_counter_ns()
    validate_counts(1)
    peak_first = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    selected = row["selected"]
    if auto._kept["choice", CPU]["selected"] != selected:
        raise RuntimeError("automatic binding changed")
    costs = {
        c["name"]: c["work_bytes"]
        for c in row["candidates"]
        if c["state"] == "eligible"
    }
    executable = set(_composed.ways(encoding().N, CPU, lacking=False))
    if _composed._apart_from(encoding().N, CPU) is not None:
        executable.add(_composed.PARTS)
    if executable != set(costs) or selected not in finalists:
        raise RuntimeError("unmatched small space")

    def ref(kind, x):
        return _reference(kind, maps.cdouble(), mask.double(), x.cdouble())

    target = reference(lambda x: ref("normal", x) + SHIFT * x, rhs.cdouble(), STEPS)
    forward = encoding()(rhs)
    adjoint = encoding().H(data)
    errors = dict(
        forward=relative(forward, ref("forward", rhs)),
        adjoint=relative(adjoint, ref("adjoint", data)),
        auto=relative(y, target),
    )
    errors["pairing"] = float(
        abs(
            torch.vdot(forward.flatten().cdouble(), data.flatten().cdouble())
            - torch.vdot(rhs.flatten().cdouble(), adjoint.flatten().cdouble())
        )
        / (forward.norm() * data.norm())
    )
    if not all(0 <= e < 2e-5 for e in errors.values()):
        raise ArithmeticError(errors)
    runs = {}
    for name in sorted(costs):
        op = encoding().N
        _composed.force(op, CPU, name)
        runs[name] = partial(solve, op)

    def check(name, result):
        op = runs[name].args[0]
        if op._kept["choice", CPU] != {"decision": "forced", "selected": name}:
            raise RuntimeError("lost plan binding")
        e = relative(result, target)
        if not 0 <= e < 2e-5:
            raise ArithmeticError(name)
        errors[name] = max(errors.get(name, 0.0), e)

    samples = measure(
        runs,
        check=check,
        synchronize=lambda: None,
        repeats=REPEATS,
        warmup=WARMUP,
        seed=980 + index,
    )
    for name, run in runs.items():
        check(name, run())
    validate_counts(len(runs) * (REPEATS + WARMUP + 1))
    if _runtime.jit_enabled() or _runtime.jit_compile_count():
        raise RuntimeError("expected installed routes")
    med = {k: statistics.median(v) for k, v in samples.items()}
    ranked = sorted(med, key=med.get)
    return dict(
        shape=shape,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        binary_bytes=Path(_composed._library(CPU)._name).stat().st_size,
        workspace=costs,
        selected=selected,
        shortlist=row["shortlist"],
        finalists=finalists,
        planning_ms=(planned - start) / 1e6,
        first_solve_ms=(first - planned) / 1e6,
        first_peak_kib=peak_first,
        process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        errors=errors,
        timings_ms=samples,
        ranked=ranked,
        loss=med[selected] / med[ranked[0]] - 1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(GRIDS)))
    opt = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(opt.index), allow_nan=False))
