"""Audit CPU map trial order across shifts and image targets."""

import argparse
import json
from statistics import mean

import torch

from bench.cg_map_choice import attempt, order
from bench.cg_map_direct import predict
from bench.cg_refinement import inputs, problem

SHIFTS = (0.00025, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.05, 0.06, 0.1, 0.25)
TARGETS = (0.001, 0.01, 0.05)
EXTRA = ("int16", "byte16x16")


@torch.no_grad()
def measure(seed, rate, shift):
    def factory():
        return inputs(seed, rate)

    trials = []
    outputs = []
    for cost, name in order((4, 16, 16), 8192, reuse=True, three=True, extra=EXTRA):
        live = []
        # Collect the screen but do not prune any finite floor during the audit.
        x, record = attempt(
            factory,
            (4, 16, 16),
            shift,
            cost,
            name,
            live,
            tolerance=float("inf"),
            reuse=True,
        )
        if not all(token.expired() for token in live):
            raise AssertionError("packed data retained")
        if x is None:
            raise AssertionError(f"unmeasured {name}")
        trials.append(dict(**record, storage=name, bytes=cost))
        outputs.append(x)
    _, _, b, gram, _ = problem(seed, rate)
    ref = torch.linalg.solve(
        gram + shift * torch.eye(len(gram), dtype=gram.dtype), b.flatten().cdouble()
    )
    for trial, x in zip(trials, outputs, strict=True):
        trial["error"] = float((x.flatten().cdouble() - ref).norm() / ref.norm())
    return dict(seed=seed, rate=rate, shift=shift, trials=trials)


def replay(row, budget, target, policy):
    if policy in ("estimate", "fallback"):
        preferred = predict(4, row["shift"], target)
    elif policy == "smallest":
        preferred = None
    elif policy == "block":
        preferred = "byte16x16"
    else:
        raise ValueError("unknown policy")
    options = [t for t in row["trials"] if t["bytes"] <= budget]
    options.sort(key=lambda t: t["bytes"])
    if policy == "fallback" and options:
        options.insert(0, options.pop())
    options.sort(key=lambda t: t["storage"] != preferred)
    products = adjoints = 0
    for i, trial in enumerate(options):
        adjoints += trial.get("extra_adjoints", 0)
        if trial.get("floor", 0) > target * 1.0001:
            continue
        products += trial["products"]
        bound = trial["bound"]
        if bound is not None and 0 <= bound <= target:
            return dict(
                selected=trial["storage"],
                attempts=i + 1,
                products=products,
                adjoints=adjoints,
                bytes=trial["bytes"],
                error=trial["error"],
            )
    return dict(
        selected=None, attempts=len(options), products=products, adjoints=adjoints
    )


def summary(rows):
    for budget in (4516, 6432, 8192):
        for target in TARGETS:
            for policy in ("smallest", "block", "estimate", "fallback"):
                results = [replay(row, budget, target, policy) for row in rows]
                accepted = [r for r in results if r["selected"]]
                if not accepted:
                    raise ValueError("no admissions")
                missed = sum(
                    result["selected"] is None
                    and any(
                        t["bytes"] <= budget and t["error"] <= target
                        for t in row["trials"]
                    )
                    for result, row in zip(results, rows, strict=True)
                )
                yield dict(
                    budget=budget,
                    target=target,
                    policy=policy,
                    accepted=len(accepted),
                    first=sum(r["attempts"] == 1 for r in accepted),
                    products=sum(r["products"] for r in results),
                    adjoints=sum(r["adjoints"] for r in results),
                    mean_bytes=round(mean(r["bytes"] for r in accepted), 1),
                    max_error=max(r["error"] for r in accepted),
                    refused_despite_accurate_trial=missed,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=argparse.FileType("r"))
    args = parser.parse_args()
    if args.replay:
        for record in summary(list(map(json.loads, args.replay))):
            print(json.dumps(record, allow_nan=False))
        return
    from mrlang import _runtime

    if _runtime.solver_library("cpu") is None:
        raise RuntimeError("native CPU CG required")
    torch.set_num_threads(1)
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in SHIFTS:
                print(
                    json.dumps(measure(seed, rate, shift), allow_nan=False), flush=True
                )


if __name__ == "__main__":
    main()
