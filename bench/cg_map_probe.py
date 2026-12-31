"""Estimate compact rejection risk before paying for CG, at the #712 budget."""

import json
import math
from pathlib import Path
from time import perf_counter_ns

import torch

from bench.cg_map_budget import image_estimates
from bench.cg_map_choice import attempt, original
from bench.cg_map_correction import TARGET, solve
from bench.cg_map_direct import predict
from bench.cg_map_formats import from_inputs
from bench.cg_refinement import inputs, problem
from bench.toeplitz_guard import relative_bound


def isotropic(meta, mask, shift):
    """Approximate the spatial estimate for isotropic normalized signals."""
    codes, scale, *_ = meta
    alpha = float((codes.double() * scale).square().mean().sqrt())
    beta = alpha * math.sqrt(float(mask.double().mean()))
    return relative_bound(
        (beta + math.hypot(beta, math.sqrt(shift) * alpha)) / 2, shift, 1.0
    )


def decision(old, estimate):
    use = estimate is not None and estimate <= TARGET
    first = old["first"]
    if use and first["selected"] is not None:
        return dict(
            storage=first["selected"],
            products=first["products"],
            error=first["error"],
            retry=False,
            miss=False,
        )
    return dict(
        storage="fp32",
        products=(first["products"] if use else 0) + old["trace"][-1]["products"],
        error=old["error"],
        retry=use,
        miss=not old["needs_fallback"],
    )


@torch.no_grad()
def measure(old):
    seed, rate, shift = old["seed"], old["rate"], old["shift"]
    preferred = predict(4, shift, TARGET)
    maps, mask, data = inputs(seed, rate)
    op, b, meta, _, source = from_inputs(maps, mask, data, 4516, preferred, reuse=True)
    del maps
    if not source.expired():
        raise AssertionError("FP32 maps still live")
    proxy = isotropic(meta, mask, shift)
    probe = image_estimates(meta, b, b, op(b), torch.zeros_like(b), shift, 0.0)[
        "spatial"
    ]
    return dict(
        seed=seed,
        rate=rate,
        shift=shift,
        preferred=preferred,
        proxy=proxy,
        probe=probe,
        baseline=decision(old, 0.0),
        isotropic=decision(old, proxy),
        rhs=decision(old, probe),
    )


@torch.no_grad()
def dispatch(seed, rate, shift, policy):
    def screen(meta, mask, shift):
        value = isotropic(meta, mask, shift)
        return value is not None and value <= TARGET

    def factory():
        return inputs(seed, rate)

    trial = dict(products=0)
    if policy != "fp32":
        live = []
        name = predict(4, shift, TARGET)
        x, trial = attempt(
            factory,
            (4, 16, 16),
            shift,
            4516,
            name,
            live,
            tolerance=TARGET,
            reuse=True,
            screen=screen if policy == "isotropic" else None,
        )
        if not all(token.expired() for token in live):
            raise AssertionError("packed data still live")
        bound = trial.get("bound")
        if bound is not None and 0 <= bound <= TARGET:
            return x, dict(
                storage=name,
                products=trial["products"],
                adjoints=trial["extra_adjoints"],
                bound=bound,
            )
        del x
    op, b = original(*factory())
    x, trace = solve(op, b, shift, TARGET)
    return x, dict(
        storage="fp32" if x is not None else None,
        products=trial["products"] + trace[-1]["products"],
        adjoints=trial.get("extra_adjoints", 0),
        bound=trace[-1]["bound"],
    )


def compare(old, index):
    seed, rate, shift = old["seed"], old["rate"], old["shift"]
    names = ["baseline", "isotropic", "fp32"]
    results = {}
    for name in names[index:] + names[:index]:
        start = perf_counter_ns()
        x, row = dispatch(seed, rate, shift, name)
        row["ms"] = (perf_counter_ns() - start) / 1e6
        results[name] = (x, row)
    _, _, b, gram, _ = problem(seed, rate)
    ref = torch.linalg.solve(
        gram + shift * torch.eye(len(gram), dtype=gram.dtype), b.flatten().cdouble()
    )
    replay = measure(old)
    for name, (x, row) in results.items():
        error = float((x.flatten().cdouble() - ref).norm() / ref.norm())
        if not error <= row["bound"] <= TARGET:
            raise AssertionError("invalid output")
        if name != "fp32":
            if (
                any(row[key] != replay[name][key] for key in ("storage", "products"))
                or error != replay[name]["error"]
            ):
                raise AssertionError("replay disagrees")
            replay[name].update(row)
        else:
            replay[name] = dict(**row, error=error)
    return replay


def main():
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    torch.set_num_threads(1)
    path = (
        Path(__file__).resolve().parents[1] / "docs/design/data/cg-map-correction.jsonl"
    )
    rows = list(map(json.loads, path.read_text().splitlines()))
    compare(rows[0], 0)
    for i, row in enumerate(rows):
        print(json.dumps(compare(row, (i // 12 + i) % 3), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
