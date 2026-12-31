"""Cross the CPU trial call path with call grouping on the #915 finalists.

Only development products are used. No planning policy or wisdom changes.
"""

import argparse
import json
import os
import random
import time
from functools import partial
from pathlib import Path

from bench.schedule_cpu_routes import _reference
from bench.schedule_regret import _median
from bench.schedule_score import DATA

ARMS = ("bound_single", "bound_batch", "public_single", "public_batch")
CALLS = 25
BATCH = 5


def block(runs, count, calls, seed):
    """Shuffle each turn and measure complete groups, including output release."""
    clock = time.perf_counter_ns
    rng = random.Random(seed)
    names = sorted(runs)
    samples = {n: [] for n in names}
    for _ in range(count):
        rng.shuffle(names)
        for n in names:
            run = runs[n]
            start = clock()
            for _ in range(calls):
                run()
            samples[n].append((clock() - start) / (calls * 1e3))
    return samples


def conditions(seed, repeat):
    # Reverse the order of conditions in the paired fresh process.
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    if repeat % 2:
        order.reverse()
    return order


def check_library(plans, runtime):
    # The public launcher sends the ASK flag via the runtime library before
    # a capability query with null operands. Only that library sees the flag.
    if plans is None or runtime is None or plans._handle != runtime._handle:
        raise ValueError("public launch and plan must use the same CPU lines library")


def finalists(row):
    """Bind the same development input to every finalist and both call paths."""
    import mrlang as mr
    import torch
    from mrlang import _apply, _composed, _packed, _runtime, _wisdom

    device = torch.device("cpu")
    if _wisdom.on() or torch.get_num_threads() != 4 or not _runtime.threads_attached():
        raise ValueError("use four CPU workers with wisdom disabled")
    check_library(_composed._library(device), _runtime.cpu_lines())
    if (
        row["library"] != _packed.content(Path(_composed._library(device)._name))
        or row["runtime"] != _packed.content(Path(_runtime.runtime("cpu")._name))
        or row["fft"] != _runtime.fft_library()
        or row["torch_version"] != str(torch.__version__)
        or row["wait_policy"] != os.getenv("OMP_WAIT_POLICY")
    ):
        raise ValueError("changed build or OpenMP wait policy")
    seed, shape = row["seed"], row["shape"]
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(4, *shape, generator=g, dtype=torch.complex64)
    mask = torch.rand(shape, generator=g)
    x = torch.randn(shape, generator=g, dtype=torch.complex64)
    original = x.clone()
    want = _reference("normal", maps.cdouble(), mask.double(), x.cdouble())
    public, bound, errors = {}, {}, {}
    for name in row["observed_finalists"]:
        op = mr.Sense(maps, mask=mask).N
        _composed.force(op, device, name)
        public[name] = partial(op, x)
        if name == _composed.PARTS:
            parts, _ = _composed._apart_from(op, device)
            bound[name] = partial(_apply._run, parts, x)
        else:
            plan = op._kept["composed", device]
            bound[name] = partial(plan._apply_native, x)

    def check():
        for name in public:
            for run in (public[name], bound[name]):
                diff = float((run() - want).abs().max() / want.abs().max())
                if not diff < 2e-5:
                    raise ArithmeticError((shape, name, diff))
                errors[name] = max(diff, errors.get(name, 0.0))
            op = public[name].func
            if op._kept["choice", device] != {"selected": name, "decision": "forced"}:
                raise RuntimeError("forced choice changed")
            if (
                name != _composed.PARTS
                and op._kept["again"][3] is not bound[name].func.__self__
            ):
                raise RuntimeError("public call did not retain the timed pass handle")
        if not torch.equal(original, x):
            raise RuntimeError("input changed")

    check()
    return public, bound, errors, check


def evaluate(public, repeat, trial_seed):
    """Measure warmed public calls separately from the selection block."""
    evaluation = {}
    for calls in (BATCH, 1) if repeat % 2 else (1, BATCH):
        block(public, 2, 1, trial_seed + 1)
        evaluation[str(calls)] = block(
            public, 21 if calls == 1 else 7, calls, trial_seed + 2
        )
    return evaluation


def capture(row, repeat):
    public, bound, errors, check = finalists(row)
    seed = row["seed"]
    order = conditions(seed, repeat)
    trials = {}
    trial_seed = seed + 10000 * repeat
    for arm in order:
        runs = public if arm.startswith("public") else bound
        calls = BATCH if arm.endswith("batch") else 1
        block(runs, 2, 1, trial_seed - 1)
        trials[arm] = block(runs, CALLS // calls, calls, trial_seed)
    check()
    evaluation = evaluate(public, repeat, trial_seed)
    check()
    return dict(
        seed=seed,
        repeat=repeat,
        order=order,
        trial_us=trials,
        evaluation_us=evaluation,
        errors=errors,
    )


def source():
    return [
        r
        for line in (DATA / "cpu-coverage.jsonl").read_text().splitlines()
        if (r := json.loads(line))["threads"] == 4
    ]


def times(samples, names, count):
    if set(samples) != names:
        raise ValueError("finalists changed")
    medians = {k: _median(v) for k, v in samples.items()}
    if any(len(v) != count for v in samples.values()):
        raise ValueError("incorrect timing budget")
    return medians


def replay(row, base, repeat):
    order = conditions(base["seed"], repeat)
    if (row["seed"], row["repeat"], row["order"]) != (base["seed"], repeat, order):
        raise ValueError("wrong development case or order")
    names = set(base["observed_finalists"])
    errors = row["errors"]
    if set(errors) != names or any(
        type(e) not in (int, float) or not 0 <= e < 2e-5 for e in errors.values()
    ):
        raise ValueError("unchecked result")
    samples = row["trial_us"]
    evaluation = row["evaluation_us"]
    if set(samples) != set(ARMS) or set(evaluation) != {"1", "5"}:
        raise ValueError("missing or unexpected timing condition")
    picks = {}
    for arm in ARMS:
        cost = times(
            samples[arm], names, CALLS // BATCH if arm.endswith("batch") else CALLS
        )
        picks[arm] = min(sorted(names), key=cost.get)
    picks["original"] = base["native"]["selected"]
    costs = [times(evaluation["1"], names, 21), times(evaluation["5"], names, 7)]
    losses = {
        k: tuple(c[n] / min(c.values()) - 1 for c in costs) for k, n in picks.items()
    }
    return picks, losses


def changes(runs, pairs):
    return sum(picks[a] != picks[b] for picks, _ in runs for a, b in pairs)


def report(rows):
    cases = source()
    if not rows or len(rows) % len(cases):
        raise ValueError("expected complete pairs of processes")
    for start in range(0, len(rows), len(cases)):
        runs = [
            replay(row, base, i // (len(cases) // 2))
            for i, (row, base) in enumerate(
                zip(rows[start : start + len(cases)], cases, strict=True)
            )
        ]
        summary = {}
        for arm in (*ARMS, "original"):
            losses = [loss[arm] for _, loss in runs]
            summary[arm] = [
                sum(x <= 0.05 for x in group) for group in zip(*losses, strict=True)
            ]

        summary["scope_changes"] = changes(
            runs, ((ARMS[0], ARMS[2]), (ARMS[1], ARMS[3]))
        )
        summary["group_changes"] = changes(
            runs, ((ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]))
        )
        yield summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeat",
        type=int,
        choices=(0, 1),
        help="capture one fresh process instead of replaying",
    )
    parser.add_argument("--archive", type=Path, default=DATA / "cpu-call-scope.jsonl")
    args = parser.parse_args()
    if args.repeat is None:
        for summary in report(
            [json.loads(line) for line in args.archive.read_text().splitlines()]
        ):
            print(json.dumps(summary))
    else:
        import torch

        torch.set_num_threads(4)
        cases = source()
        width = len(cases) // 2
        for row in cases[args.repeat * width :][:width]:
            print(json.dumps(capture(row, args.repeat), allow_nan=False), flush=True)
