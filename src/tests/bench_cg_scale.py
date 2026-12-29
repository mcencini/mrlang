"""CPU shift experiment when setting the shift already needed the normal's scale."""

import itertools
import json
import math
import statistics
from functools import partial

import torch
from bench_auto_cg import cases, proposal, screened, trial
from mrlang import _precond


def scaled(normal, b, lam, iters, *, top):
    """Use only the estimate supplied for this same normal. Never compute one."""
    if not math.isfinite(top) or top <= 0:
        return None, "invalid supplied scale"
    if lam >= top * (_precond._LEAST**-2):
        return None, "small spread at supplied scale"
    return proposal(normal, b, lam, iters)


def compare(encoding, b, lam, top, iters=300, tol=1e-5):
    """Every ordering once, with a shared plain control in each round."""
    normal = encoding.N
    policies = dict(plain=None, screened=screened, scaled=partial(scaled, top=top))
    for policy in policies.values():
        trial(normal, b, lam, iters, tol, policy)
    rounds = []
    for order in itertools.permutations(policies):
        answers, records = {}, {}
        for name in order:
            answers[name], records[name] = trial(
                normal, b, lam, iters, tol, policies[name]
            )
        plain = answers["plain"]
        for name in ("screened", "scaled"):
            records[name]["relative_difference"] = float(
                (answers[name] - plain).norm() / plain.norm()
            )
        rounds.append(records)
    reached = all(row["residual"] <= tol for run in rounds for row in run.values())
    speedup = {
        name: (
            statistics.median(
                run["plain"]["total_ms"] / run[name]["total_ms"] for run in rounds
            )
            if reached
            else None
        )
        for name in ("screened", "scaled")
    }
    return dict(top=top, lam=lam, reached=reached, speedup=speedup, rounds=rounds)


if __name__ == "__main__":
    torch.manual_seed(259)
    torch.set_num_threads(1)
    for name, encoding, b, top in cases():
        for ratio in (0.0001, 0.001, 0.01, 0.1, 1, 10):
            result = compare(encoding, b, top * ratio, top)
            row = dict(name=name, ratio=ratio, **result)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
