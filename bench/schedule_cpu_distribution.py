"""Measure CPU work distribution with one transform graph and two owners.

Only synthetic development inputs. Run each build and repeat in a fresh process.
"""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench.schedule_cpu_call_scope import check_library
from bench.schedule_cpu_reuse import PREFIX, STEPS
from bench.schedule_regret import _median
from bench.schedule_resources import integer
from bench.schedule_score import DATA

SHAPES = (
    (16, 16),
    (4, 8, 8),
    (32, 48),
    (6, 16, 16),
    (64, 64),
    (16, 16, 16),
    (96, 128),
    (12, 32, 32),
)
RECHECK = (
    (24, 24),
    (4, 12, 12),
    (48, 64),
    (12, 16, 16),
    (64, 96),
    (6, 32, 32),
    (128, 128),
    (16, 32, 32),
)
OWNERS = ("coils", "passes")
WORKERS = (1, 2, 4)
MORE = 32


def cases(repeat, recheck=False):
    # The second process reverses the order of the matched pairs.
    rows = [
        (s, c, (9500 if recheck else 9400) + 2 * i + j)
        for i, s in enumerate(RECHECK if recheck else SHAPES)
        for j, c in enumerate((4, 8))
    ]
    random.Random(940).shuffle(rows)
    return rows[::-1] if repeat else rows


def pair(report):
    """Match the exact fallback graph, including transform and fusion order."""
    name = report["selected"]
    if report["decision"] != "formula" or not name or not name.endswith(" / coils"):
        return None
    graph = name.removesuffix(" / coils")
    out = {}
    for c in report["candidates"]:
        plan, _, owner = c["name"].rpartition(" / ")
        if plan == graph and owner in OWNERS and c["state"] == "eligible":
            if owner in out:
                raise ValueError("ambiguous owner")
            if any(
                not integer(c.get(k)) or c[k] < 0
                for k in ("work_bytes", "launches", "moved_bytes")
            ):
                return None
            out[owner] = c
    if set(out) != set(OWNERS):
        return None
    rule, other = (out[a] for a in OWNERS)
    if other["work_bytes"] > rule["work_bytes"] or any(
        rule[k] != other[k] for k in ("launches", "moved_bytes")
    ):
        return None
    return out


def capture(shape, coils, seed, repeat, selector=pair, *, additional=MORE):
    import mrlang as mr
    import torch
    from mrlang import _composed, _native

    from bench.schedule_cg_reuse import SHIFT, reference, relative
    from bench.schedule_cpu_routes import _reference

    device = torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    mask = torch.rand(shape, generator=g)
    rhs = [torch.randn(shape, dtype=torch.complex64, generator=g) for _ in range(2)]
    before = [a.clone() for a in (maps, mask, *rhs)]
    wide, weights = maps.cdouble(), mask.double()

    def system(x):
        return _reference("normal", wide, weights, x) + SHIFT * x

    def normal():
        return mr.Sense(maps, mask=mask).N

    want = [reference(system, b.cdouble(), STEPS) for b in rhs]
    start = perf_counter_ns()
    report = _composed.told(normal(), device)
    plans = selector(report)
    discovery = (perf_counter_ns() - start) / 1e6
    if plans is None:
        raise ValueError("need a matched pair under the fallback budget")
    rng = random.Random(seed + 10000 * repeat)
    owners = OWNERS if selector is pair else tuple(plans)
    samples = {k: [] for k in owners}
    ops, handles, errors = {}, {}, {}
    for i in range(PREFIX + additional):
        for owner in rng.sample(owners, len(owners)):
            name = plans[owner]["name"]
            start = perf_counter_ns()
            if i == 0:
                ops[owner] = normal()
                _composed.force(ops[owner], device, name)
            op = ops[owner]
            y = mr.cg(op, rhs[i % 2], lam=SHIFT, iters=STEPS, tol=0.0)
            samples[owner].append((perf_counter_ns() - start) / 1e6)
            stats = _native.solves(y)[0]
            handle = op._kept["composed", device]
            if handle is None or handle is not handles.setdefault(owner, handle):
                raise RuntimeError("retained normal changed")
            if (stats.count, stats.steps) != (1, STEPS) or op._kept[
                "choice", device
            ] != {"selected": name, "decision": "forced"}:
                raise RuntimeError("unexpected solve or plan")
            err = relative(y.cdouble(), want[i % 2])
            if not err < 2e-5:
                raise ArithmeticError((shape, owner, err))
            errors[owner] = max(err, errors.get(owner, 0))
    if any(
        not torch.equal(a, b) for a, b in zip(before, (maps, mask, *rhs), strict=True)
    ):
        raise RuntimeError("input changed")
    return dict(
        shape=shape,
        coils=coils,
        seed=seed,
        repeat=repeat,
        plans=plans,
        discovery_ms=discovery,
        solves_ms=samples,
        errors=errors,
    )


def collect(repeat, threads, recheck=False):
    import torch
    from mrlang import _composed, _packed, _runtime, _wisdom

    torch.set_num_threads(threads)
    if (
        _wisdom.on()
        or torch.get_num_threads() != threads
        or not _runtime.threads_attached()
    ):
        raise ValueError("need attached CPU workers with wisdom off")
    lib = _runtime.cpu_lines()
    check_library(_composed._library(torch.device("cpu")), lib)
    meta = dict(
        library=_packed.content(Path(lib._name)),
        runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
        fft=_runtime.fft_library(),
        torch_version=str(torch.__version__),
        threads=threads,
        wait_policy=os.getenv("OMP_WAIT_POLICY"),
    )
    with torch.no_grad():
        for case in cases(repeat, recheck):
            print(
                json.dumps(dict(**meta, **capture(*case, repeat)), allow_nan=False),
                flush=True,
            )


def select(plans, coils, prefix, remaining):
    """Decide without looking at the later solve times."""
    if not integer(coils) or coils < 1 or not integer(remaining) or remaining < 0:
        raise ValueError("invalid coil count or reuse")
    if set(prefix) != set(OWNERS):
        raise ValueError("need both owners")
    for seq in prefix.values():
        _median(seq)
        if len(seq) != PREFIX:
            raise ValueError("expected four paired solves")
    first, second = (prefix[k] for k in OWNERS)
    # #938 suggests cheap sharing when only three passes per coil have
    # to meet. Keep coil ownership for deeper graphs.
    shallow = plans["coils"]["launches"] <= 3 * coils
    # The extra cost includes the alternate bind. Only warm pairs vote.
    wins = all(b <= 0.95 * a for a, b in zip(first[1:], second[1:], strict=True))
    repays = (median(first[1:]) - median(second[1:])) * remaining >= sum(second)
    return {
        "coils": "coils",
        "passes": "passes",
        "depth": "passes" if shallow else "coils",
        "paired": "passes" if wins and repays else "coils",
    }


def score(row):
    """Charge each static arm one bind. A trial pays for both prefixes."""
    samples = row["solves_ms"]
    plans = row["plans"]
    errors = row["errors"]
    for table in (plans, samples, errors):
        if set(table) != set(OWNERS):
            raise ValueError("missing or extra arm")
    if any(type(x) not in (int, float) or not 0 <= x < 2e-5 for x in errors.values()):
        raise ValueError("unverified result")
    checked = pair(
        dict(
            decision="formula",
            selected=plans["coils"]["name"],
            candidates=list(plans.values()),
        )
    )
    if checked != plans:
        raise ValueError("unmatched graph, ownership or budget")
    _median([row["discovery_ms"]])
    for seq in samples.values():
        _median(seq)
        if len(seq) != PREFIX + MORE:
            raise ValueError("incomplete timing sequence")
    prefix = {k: v[:PREFIX] for k, v in samples.items()}
    picks = select(plans, row["coils"], prefix, MORE)
    totals = {}
    for policy, arm in picks.items():
        charge = sum(samples[arm])
        if policy == "paired":
            charge += sum(prefix["coils" if arm == "passes" else "passes"])
        totals[policy] = charge + row["discovery_ms"]
    return picks, totals


def summary(rows):
    if not rows:
        raise ValueError("empty comparison")
    runs = [score(r) for r in rows]
    result = {}
    for policy in runs[0][0]:
        ratios = [c[policy] / c["coils"] for _, c in runs]
        result[policy] = dict(
            observations=len(runs),
            shared=sum(p[policy] == "passes" for p, _ in runs),
            total_ms=sum(c[policy] for _, c in runs),
            median_ratio=median(ratios),
            wins=sum(r <= 0.95 for r in ratios),
            losses=sum(r > 1.05 for r in ratios),
            worst_ratio=max(ratios),
            near_best=sum(
                c[policy] <= 1.05 * min(c[a] for a in OWNERS) for _, c in runs
            ),
        )
    return result


def report(rows, recheck=False):
    """Require the complete counterbalanced experiment before aggregating."""
    if (
        len(
            {
                (r["runtime"], r["fft"], r["torch_version"], r["wait_policy"])
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("inconsistent runtime")
    workers = (4,) if recheck else WORKERS
    builds = {r["library"] for r in rows}
    if len(builds) != 2 or not all(isinstance(b, str) and b for b in builds):
        raise ValueError("expected two build identifiers")
    if len(rows) != len(cases(0, recheck)) * 4 * len(workers):
        raise ValueError("wrong number of observations")
    for b in builds:
        for t in workers:
            for i in (0, 1):
                group = [
                    r
                    for r in rows
                    if (r["library"], r["threads"], r["repeat"]) == (b, t, i)
                ]
                if [(tuple(r["shape"]), r["coils"], r["seed"]) for r in group] != cases(
                    i, recheck
                ):
                    raise ValueError("unexpected development pairs or order")
    return {
        "all": summary(rows),
        **{
            f"{t} threads {d}D": summary(
                [r for r in rows if r["threads"] == t and len(r["shape"]) == d]
            )
            for t in workers
            for d in (2, 3)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=WORKERS)
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    file = (
        "cpu-distribution-recheck.jsonl" if args.recheck else "cpu-distribution.jsonl"
    )
    if args.threads is None and args.repeat is None:
        rows = [
            json.loads(line)
            for line in (args.archive or DATA / file).read_text().splitlines()
        ]
        print(json.dumps(report(rows, args.recheck), allow_nan=False, indent=2))
    elif args.threads is None or args.repeat is None:
        parser.error("collection needs both --threads and --repeat")
    else:
        if args.archive is not None:
            parser.error("collection cannot use an archive")
        if args.recheck and args.threads != 4:
            parser.error("recheck needs four workers")
        collect(args.repeat, args.threads, args.recheck)
