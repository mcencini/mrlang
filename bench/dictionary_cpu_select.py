"""CPU development replay of calibrated dictionary choices on SENSE data."""

import json
from dataclasses import asdict
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._tune_dictionary import _build

from bench.dictionary_reconstruction import fixture


@torch.no_grad()
def measure(seed, complex_rows, shuffled):
    op, data, atoms, rates, _, _ = fixture(seed, complex_rows, 40, count=4096)
    if shuffled:
        perm = torch.randperm(len(atoms), generator=torch.Generator().manual_seed(seed))
        atoms, rates = atoms[perm], rates[perm]
    values = rates[:, None]
    normal = op.N
    b = op.H(data)
    initial = mr.cg(normal, b, iters=8)
    # Use the 0.02 rate tolerance of the dictionary reconstruction study.
    plan = mr.tune_dictionary(
        atoms, initial, values, matches=2, projections=41, max_value_rmse=0.02, rounds=5
    )
    methods = [t.method for t in plan.trials]
    times = {name: [] for name in methods}
    images = {}
    labels = {}
    for i in range(2 * len(methods)):
        i %= len(methods)
        for name in methods[i:] + methods[:i]:
            start = perf_counter_ns()
            d = _build(name, atoms, values)
            d.match(initial)
            result = mr.fista(
                normal,
                b,
                mr.priors.InDictionary(d),
                x0=initial.clone(),
                iters=40,
                step=0.95,
            )
            last = d.match(result)
            times[name].append((perf_counter_ns() - start) / 1e6)
            images[name] = result
            labels[name] = last.index
    for name in ("ordered", "regrouped"):
        assert torch.equal(images[name], images["compact"])
        assert torch.equal(labels[name], labels["compact"])
    return dict(
        seed=seed,
        complex=complex_rows,
        shuffled=shuffled,
        chosen=plan.chosen.method,
        tuning_ms=plan.tuning_ns / 1e6,
        trials=[asdict(t) for t in plan.trials],
        replay_ms=times,
        changed_final=float((labels["ordinary"] != labels["compact"]).double().mean()),
        rate_rmse=float(
            (rates[labels["ordinary"].long()] - rates[labels["compact"].long()])
            .square()
            .mean()
            .sqrt()
        ),
        image_error=float(
            (images["ordinary"] - images["compact"]).norm() / images["ordinary"].norm()
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    measure(254, False, False)  # load CPU modules and warm the formula reader
    for seed in (254, 255):
        for shuffled in (False, True):
            for complex_rows in (False, True):
                print(
                    json.dumps(measure(seed, complex_rows, shuffled), allow_nan=False),
                    flush=True,
                )
