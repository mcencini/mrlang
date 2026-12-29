"""Fresh, paired evaluation of frozen choices. No model fitting or device discovery.

Supply zero-argument callables on fixed inputs. Include all eligible candidates,
even those dropped by the search. Synchronize the actual execution stream(s).
Validate outside the timed section. Keep setup and first-use costs separate.
"""

import random
import statistics
import time

from bench.schedule_regret import audit
from bench.schedule_trace import decision


def evaluate_native(row, prepare, **timing):
    """Prepare each forced variant once, checking the planner's returned trace.

    prepare(name) returns (forced_decision, zero_argument_callable). The
    caller owns compilation, device synchronization and numerical checks.
    """
    decision(row)
    runs = {}
    for candidate in row["candidates"]:
        if candidate["state"] != "eligible":
            continue
        name = candidate["name"]
        forced, run = prepare(name)
        decision(forced)
        if any(forced[k] != row[k] for k in ("case", "level", "parent")):
            raise ValueError("forcing changed the decision context")
        if forced["decision"] != "forced" or forced["selected"] != name:
            raise ValueError("the planner did not select the requested schedule")
        runs[name] = run
    return decision(row, measure(runs, **timing))


def measure(
    runs,
    *,
    check,
    synchronize,
    repeats=9,
    warmup=2,
    seed=412,
    clock=time.perf_counter_ns,
):
    """Call check(name, output) once per variant. It must raise on disagreement."""
    if not runs or type(repeats) is not int or repeats < 2:
        raise ValueError("need variants and at least two rounds")
    if type(warmup) is not int or warmup < 1:
        raise ValueError("need a warmup round")
    rng = random.Random(seed)
    names = sorted(runs)
    samples = {name: [] for name in names}
    for step in range(-warmup, repeats):
        rng.shuffle(names)
        for name in names:
            run = runs[name]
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
            del output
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
