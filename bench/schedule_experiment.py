"""Fresh, paired evaluation of frozen choices. No model fitting or device discovery.

Supply zero-argument callables on fixed inputs. Include all eligible candidates,
even those dropped by the search. Synchronize the actual execution stream(s).
Validate outside the timed section. Keep setup and first-use costs separate.
"""

import random
import statistics
import time

from bench.schedule_regret import audit
from bench.schedule_resources import integer
from bench.schedule_trace import decision


def evaluate_native(row, prepare, **timing):
    """Reassert the forced plan before every run, outside the timer.

    prepare(name) returns (forced_decision, zero_argument_callable). The
    caller owns compilation, device synchronization and numerical checks.
    """
    decision(row)
    names = [
        c["name"]
        for c in row["candidates"]
        if c["state"] == "eligible" and c["name"] not in row.get("wrong_results", {})
    ]
    if not names:
        return decision(row)

    def activate(name):
        forced, run = prepare(name)
        decision(forced)
        if any(forced[k] != row[k] for k in ("case", "level", "parent")):
            raise ValueError("forcing changed the decision context")
        if forced["decision"] != "forced" or forced["selected"] != name:
            raise ValueError("the planner did not select the requested schedule")
        return run

    samples = measure(names, activate=activate, **timing)
    result = decision(row, samples)
    if row["selected"] in samples:
        baseline = samples[row["selected"]]
        paired = {}
        for name, values in samples.items():
            ratios = [v / b for v, b in zip(values, baseline, strict=True)]
            paired[name] = {"median": statistics.median(ratios), "mad": _mad(ratios)}
        result["paired_ratio_to_selected"] = paired
    return result


def measure(
    runs,
    *,
    check,
    synchronize,
    repeats=9,
    warmup=2,
    seed=412,
    clock=time.perf_counter_ns,
    activate=None,
):
    """Call check(name, output) once per variant. It must raise on disagreement."""
    if not runs or not integer(repeats) or repeats < 2:
        raise ValueError("need variants and at least two rounds")
    if not integer(warmup) or warmup < 1:
        raise ValueError("need a warmup round")
    rng = random.Random(seed)
    names = sorted(runs)
    samples = {name: [] for name in names}
    for step in range(-warmup, repeats):
        rng.shuffle(names)
        for name in names:
            run = runs[name] if activate is None else activate(name)
            synchronize()
            start = clock()
            output = run()
            synchronize()
            elapsed = clock() - start
            if step == -warmup:
                check(name, output)
            if step >= 0:
                if elapsed <= 0:
                    raise ValueError("increase work per run for this timer")
                samples[name].append(elapsed / 1e6)
            del output, run
    return samples


def compare(
    *,
    case,
    evaluation_ms,
    generated,
    shipped,
    shortlist,
    selected,
    reference_ms=None,
):
    """Split the search loss from the gap to a historical implementation.

    Supply evaluation times for the whole declared legal space on small problems.
    With a partial enumeration, best_observed_ms is only a restricted baseline.
    """
    retained = list(generated)
    if not set(retained) <= evaluation_ms.keys():
        raise ValueError("missing generated candidate evaluation")
    record = {
        "case": case,
        "generated": retained,
        "shipped": shipped,
        "shortlist": shortlist,
        "selected": selected,
        "evaluation_ms": {key: evaluation_ms[key] for key in retained},
    }
    if reference_ms is not None:
        record["reference_ms"] = reference_ms
    result = audit(record)
    observed = audit(
        {**record, "generated": list(evaluation_ms), "evaluation_ms": evaluation_ms}
    )
    best = observed["best_generated_ms"]
    result["best_observed_ms"] = best
    result["observed_vs_reference"] = observed["generation_vs_reference"]
    result["search_loss"] = result["best_generated_ms"] / best - 1
    result["median_absolute_deviation_ms"] = {
        key: _mad(values) for key, values in evaluation_ms.items()
    }
    return result


def _mad(values):
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)
