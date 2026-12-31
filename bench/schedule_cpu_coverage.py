"""Audit a small CPU development space with fresh trials and separate evaluations.

Run in a dedicated process with MRLANG_WISDOM=0. Only the CPU timing switch
and a transparent observer on _in_turns are patched during planning.
"""

import argparse
import json
import os
import platform
from functools import partial
from pathlib import Path
from unittest.mock import patch

from bench.schedule_cpu_routes import _reference
from bench.schedule_experiment import measure
from bench.schedule_regret import _median, audit
from bench.schedule_resources import integer
from bench.schedule_search import native_candidates, retention
from bench.schedule_trace import decision

GRIDS = ((16, 16), (32, 48), (64, 64), (12, 10, 16), (16, 16, 16), (24, 24, 32))


def bounded(rows, fallback, trial, evaluation, *, shortlist, width, cap):
    """Match measured calls per policy. Cap the planner's intermediate bytes."""
    eligible = native_candidates(rows)
    names = {r["name"] for r in eligible}
    if not names or names != trial.keys() or names != evaluation.keys():
        raise ValueError("need both independent timing tables for every eligible name")
    # told() lists kernels last. The actual shortlist can put them second
    # among tied predictions. Preserve the observed order at equal cost.
    if len(set(shortlist)) != len(shortlist) or not set(shortlist) <= names:
        raise ValueError("unmatched shortlist")
    order = {name: i for i, name in enumerate(shortlist)}
    eligible.sort(key=lambda c: order.get(c["name"], len(order)))
    if not integer(cap) or cap < 0:
        raise ValueError("invalid workspace cap")
    if (
        len({len(v) for v in trial.values()}) != 1
        or len({len(v) for v in evaluation.values()}) != 1
    ):
        raise ValueError("unbalanced rounds")
    times = {n: _median(trial[n]) for n in names}
    for values in evaluation.values():
        _median(values)
    for r in eligible:
        if (
            not integer(r.get("work_bytes"))
            or r["work_bytes"] < 0
            or r.get("predicted_s") is None
        ):
            raise ValueError("unknown cost or workspace")
    pool = [r for r in eligible if r["work_bytes"] <= cap]
    fits = [r["name"] for r in pool]
    if fallback not in fits:
        raise ValueError("fallback exceeds cap")

    def features(row):
        plan, _, owner = row["name"].partition(" / ")
        return [("plan", plan), ("owner", owner)]

    results = {}
    for policy in ("rank", "greedy", "exact"):
        group = retention(
            pool,
            fallback=fallback,
            width=width,
            structure=features,
            pressure={"work_bytes": [0]},
            score=lambda r: r["predicted_s"],
            policy=policy,
        )
        kept = group["retained"]
        selected = min(kept, key=times.get)
        # All eligible ways use one installed binary. The alternative
        # shortlists do not change the build or ship different code.
        loss = audit(
            dict(
                case="bounded",
                generated=fits,
                shipped=fits,
                shortlist=kept,
                selected=selected,
                evaluation_ms={n: evaluation[n] for n in fits},
            )
        )
        results[policy] = dict(
            **group,
            selected=selected,
            ranking_loss=loss["ranking_loss"],
            selection_loss=loss["selection_loss"],
            total_loss=loss["selected_ms"] / loss["best_generated_ms"] - 1,
        )
    return dict(cap_bytes=cap, feasible=fits, policies=results)


def observe(op, device):
    from mrlang import _choices, _composed, _wisdom

    if _wisdom.on():
        raise ValueError("set MRLANG_WISDOM=0 before starting")
    turns = _choices._in_turns
    seen = []

    def observe_turns(ways, close, *args, **kwargs):
        shortlist = list(close)
        took, timed = turns(ways, close, *args, **kwargs)
        seen.append((shortlist, dict(took), list(timed)))
        return took, timed

    with (
        patch.object(_choices, "tries", return_value=True),
        patch.object(_choices, "_in_turns", observe_turns),
    ):
        row = _composed.told(op, device)
    matches = [(s, f) for s, t, f in seen if t == row["trial_ms"]]
    if len(matches) != 1:
        raise ValueError("expected one matching live pass trial")
    shortlist, final = matches[0]
    if row["selected"] not in final or not set(final) <= row["trial_ms"].keys():
        raise ValueError("unexpected finalists")
    return dict(row, shortlist=shortlist), final


def run(shape, seed, width=3):
    import mrlang as mr
    import torch
    from mrlang import _composed, _packed, _runtime

    device = torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(4, *shape, generator=g, dtype=torch.complex64)
    mask = torch.rand(shape, generator=g)
    x = torch.randn(shape, generator=g, dtype=torch.complex64)

    def normal():
        return mr.Sense(maps, mask=mask).N

    row, final = observe(normal(), device)
    rows = row["candidates"]
    costs = {c["name"]: c["work_bytes"] for c in native_candidates(rows)}
    # Freshly enumerate executable names without requesting rejected forms.
    executable = _composed.ways(normal(), device, lacking=False)
    if _composed._apart_from(normal(), device) is not None:
        executable[_composed.PARTS] = None
    if set(executable) != {
        r["name"] for r in rows if r["state"] in ("eligible", "refused")
    }:
        raise ValueError("trace disagrees with executable names")
    if costs.keys() != executable.keys():
        raise ValueError(
            "this small-space experiment requires every executable way to fit"
        )
    if torch.get_num_threads() > 1 and not _runtime.threads_attached():
        raise RuntimeError("native CPU workers are not attached")
    fallback = next(iter(executable))
    want = _reference("normal", maps.cdouble(), mask.double(), x.cdouble())
    runs, errors = {}, {}
    for name in costs:
        op = normal()
        _composed.force(op, device, name)
        runs[name] = partial(op, x)

    def check(name, result):
        error = float((result - want).abs().max() / want.abs().max())
        if not error < 2e-5:
            raise ArithmeticError((shape, name, error))
        errors[name] = max(error, errors.get(name, 0.0))

    # Replay every bounded policy on the same calls, then score against
    # a disjoint randomized block. Check again after warming each handle.
    time = partial(measure, runs, check=check, synchronize=lambda: None)
    trial = time(repeats=3, seed=seed + 1000)
    evaluation = time(repeats=11, seed=seed + 2000)
    for name, call in runs.items():
        check(name, call())
        if call.func._kept["choice", device] != {
            "selected": name,
            "decision": "forced",
        }:
            raise RuntimeError("forced choice changed")
    native = decision(row, evaluation)
    # The legacy trace combines screening and the final pick when the
    # preliminary times are unavailable. Keep its meaning unambiguous.
    native["combined_selection_loss"] = native.pop("selection_loss")
    times = native["median_ms"]
    best_final = min(times[n] for n in final)
    best_timed = min(times[n] for n in row["trial_ms"])
    return dict(
        shape=shape,
        seed=seed,
        threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),
        machine=platform.machine(),
        fft=_runtime.fft_library(),
        width=width,
        wait_policy=os.getenv("OMP_WAIT_POLICY"),
        runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
        library=_packed.content(Path(_composed._library(device)._name)),
        reported=len(rows),
        executable=list(executable),
        errors=errors,
        native=native,
        observed_finalists=final,
        screening_loss=best_final / best_timed - 1,
        final_choice_loss=times[row["selected"]] / best_final - 1,
        trial_ms=trial,
        budgets=[
            bounded(
                rows,
                fallback,
                trial,
                evaluation,
                shortlist=row["shortlist"],
                width=width,
                cap=cap,
            )
            for cap in sorted({costs[fallback], max(costs.values())})
        ],
    )


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--width", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for index, shape in enumerate(GRIDS):
        print(
            json.dumps(run(shape, 9130 + index, args.width), allow_nan=False),
            flush=True,
        )
