"""Profile bound CPU SENSE corrections and a first-round cost heuristic."""

import json
import random
import resource
from statistics import median
from time import perf_counter_ns

import torch

from bench.cg_refinement import TOL, problem, solve


def profile(seed, rate, shift, repeats=5):
    full, low, b, gram, size, wide, setup = problem(seed, rate, profile=True)
    rhs = b.flatten().cdouble()
    system = gram + shift * torch.eye(len(rhs), dtype=gram.dtype)
    ref = torch.linalg.solve(system, rhs)
    torch.testing.assert_close(low(b), wide(b), rtol=2e-5, atol=2e-6)
    variants = {
        "fp32": None,
        "refine32": full,
        "widened": wide,
        "bf16": low,
        "early": low,
    }
    samples = {name: [] for name in variants}
    order = list(variants)
    gen = random.Random(seed)
    for turn in range(repeats + 1):
        gen.shuffle(order)
        for name in order:
            start = perf_counter_ns()
            x, status, trace = solve(
                full, variants[name], b, shift, bound=True, early=name == "early"
            )
            elapsed = (perf_counter_ns() - start) / 1000
            if x is None:
                raise AssertionError("unverified solve")
            v = x.flatten().cdouble()
            residual = float((system @ v - rhs).norm() / rhs.norm())
            if not residual <= TOL:
                raise AssertionError("dense residual failed")
            if turn:
                samples[name].append(
                    dict(
                        status=status,
                        solve_us=elapsed,
                        residual=residual,
                        error=float((v - ref).norm() / ref.norm()),
                        inner_us=sum(r["cg_us"] for r in trace if r["kind"] == "bf16"),
                        control_us=sum(
                            r["cg_us"] for r in trace if r["kind"] == "fp32"
                        ),
                        check_us=sum(r["check_us"] for r in trace),
                        rounds=len(trace),
                    )
                )
    for name, runs in samples.items():
        # Count products outside timing. Binding may change arithmetic, so
        # verify the status, rounds and dense residual against the timed runs.
        counted, status, history = solve(
            full, variants[name], b, shift, early=name == "early"
        )
        if (
            counted is None
            or status != runs[0]["status"]
            or len(history) != runs[0]["rounds"]
        ):
            raise AssertionError("counted replay took a different path")
        replay = float((system @ counted.flatten().cdouble() - rhs).norm() / rhs.norm())
        if abs(replay - runs[0]["residual"]) > 1e-7:
            raise AssertionError("counted replay residual changed")
        if len({(r["status"], r["rounds"]) for r in runs}) != 1:
            raise AssertionError("unstable solve path")
        record = {
            k: median(r[k] for r in runs)
            for k in ("inner_us", "control_us", "check_us", "solve_us")
        }
        yield dict(
            seed=seed,
            rate=rate,
            shift=shift,
            name=name,
            first_residual=history[0]["residual"],
            products=sum(r["products"] + 1 for r in history),
            status=runs[0]["status"],
            rounds=runs[0]["rounds"],
            setup_bf16_us=setup,
            map_bytes=size
            + {"bf16": size // 2, "early": size // 2, "widened": size}.get(name, 0),
            residual=max(r["residual"] for r in runs),
            error=max(r["error"] for r in runs),
            samples_us=[r["solve_us"] for r in runs],
            **record,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )


def main():
    torch.set_num_threads(1)
    for seed in range(254, 260):
        for rate in (0.5, 0.2):
            for shift in (0.1, 0.001):
                for record in profile(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
