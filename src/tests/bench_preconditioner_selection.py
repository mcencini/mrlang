"""One-worker end-to-end comparisons with a fixed CPU Krylov method."""

from dataclasses import replace
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _circulant_solve
from test_field_split import problem as fields
from test_problem_circulant import radial, weighted
from test_problem_jacobi import problem as cartesian
from test_screened_poisson import _image


def compare(name, problem, reference=None, rounds=5):
    elapsed = {None: [], "auto": []}
    setup = []
    answers = {}
    original = _circulant_solve.scaled

    def enter(*args, **kwargs):
        if turn:
            setup.append((perf_counter_ns() - start) / 1e6)
        return original(*args, **kwargs)

    opts = dict(method="cg", iters=500, check=2, accuracy=1e-5)
    with patch.object(_circulant_solve, "scaled", enter):
        for turn in range(rounds + 1):
            for choice in reversed(elapsed) if turn % 2 else elapsed:
                start = perf_counter_ns()
                out = mr.solve(problem, precond=choice, **opts)
                milliseconds = (perf_counter_ns() - start) / 1e6
                if turn:
                    elapsed[choice].append(milliseconds)
                    answers[choice] = out
    for choice, out in answers.items():
        r = out.result
        rel = (
            r.normal_residual / r.initial_normal_residual
            if isinstance(problem, mr.LeastSquares)
            else r.residual / r.initial_residual
        )
        assert rel <= opts["accuracy"]
        err = (
            None
            if reference is None
            else float((r.x - reference).norm() / reference.norm())
        )
        print(
            name,
            choice,
            out.preconditioner,
            r.iterations,
            out.peak_planned_bytes,
            round(median(elapsed[choice]), 3),
            round(median(setup), 3) if choice and setup else None,
            rel,
            err,
            flush=True,
        )


def calibrate(name, problem):
    plan = mr.tune_solve(problem, method="cg", iters=500, check=2, rounds=5)
    print(
        name,
        "calibration ms",
        round(plan.tuning_ns / 1e6, 3),
        "selected",
        plan.selected.precond,
        plan.reason,
    )
    for trial in plan.trials:
        if not trial.rejection:
            print(
                trial.precond,
                "median ms",
                round(trial.median_ns / 1e6, 3),
                "steps",
                trial.samples[0].iterations,
                "worst residual",
                max(trial.relative_residuals),
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(259)
    print("case choice scaling steps planned_B total_ms setup_ms residual image_error")
    task, truth = weighted()
    compare("weighted", task, truth)
    sense = radial()
    compare("radial", sense)
    compare("shifted", replace(sense, damp=5))
    compare("Cartesian", cartesian())
    compare("fields", fields(16))
    compare("masked", _image(32, 0.001))
    calibrate("weighted", task)
    calibrate("radial", sense)
    calibrate("thin radial", radial(False))
    calibrate("fields", fields(16))
