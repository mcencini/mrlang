"""Profile public CPU normals using a private lines build, with clean controls."""

import argparse
import ctypes
import json
import math
import os
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench.schedule_cpu_call_scope import check_library
from bench.schedule_cpu_distribution import OWNERS, pair
from bench.schedule_cpu_routes import _reference
from bench.schedule_resources import integer
from bench.schedule_score import DATA

KEYS = (
    "regions region_ns callbacks busy_ns checks stalls wait_ns "
    "transforms fft_bytes scratch_requested"
).split()
SHAPES = ((64, 64), (16, 16, 16), (96, 128), (12, 32, 32))
BATCH = 6
BLOCKS = 3


def cases(repeat):
    order = [
        (s, c, 9600 + 2 * i + j)
        for i, s in enumerate(SHAPES)
        for j, c in enumerate((4, 8))
    ]
    random.Random(944).shuffle(order)
    return order[::-1] if repeat else order


def counters(lib):
    read = getattr(lib, "cpu_waits_read", None)
    if read is None:
        return None
    read.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint]
    read.restype = ctypes.c_int
    values = (ctypes.c_uint64 * len(KEYS))()

    def take():
        if read(values, len(KEYS)):
            raise RuntimeError("CPU probe requires an idle matching library")
        return dict(zip(KEYS, values, strict=True))

    return take


def capture(shape, coils, seed, repeat, take, selector=pair, batch=BATCH):
    import mrlang as mr
    import torch
    from mrlang import _composed

    device = torch.device("cpu")
    gen = torch.Generator().manual_seed(seed)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=gen)
    mask = torch.rand(shape, generator=gen)
    x = torch.randn(shape, dtype=torch.complex64, generator=gen)
    keep = [a.clone() for a in (maps, mask, x)]
    want = _reference("normal", maps.cdouble(), mask.double(), x.cdouble())

    def normal():
        return mr.Sense(maps, mask=mask).N

    ways = selector(_composed.told(normal(), device))
    if ways is None:
        raise ValueError("unmatched work distributions")
    ops, handles, errors = {}, {}, {}
    if selector is pair:
        ways = {k: ways[k] for k in OWNERS}
    for owner in ways:
        op = ops[owner] = normal()
        _composed.force(op, device, ways[owner]["name"])
        handles[owner] = op._kept["composed", device]

    def check(owner, y):
        op = ops[owner]
        if (
            handles[owner] is None
            or op._kept["again"][3] is not handles[owner]
            or op._kept["choice", device]
            != {"decision": "forced", "selected": ways[owner]["name"]}
        ):
            raise RuntimeError("forced handle changed")
        err = float((y.cdouble() - want).abs().max() / want.abs().max())
        if not err < 2e-5:
            raise ArithmeticError(err)
        errors[owner] = max(errors.get(owner, 0), err)

    baseline = None
    runs = {k: [] for k in ways}
    rng = random.Random(seed + 100 * repeat)
    for i in range(BLOCKS + 1):
        for owner in rng.sample(list(ways), len(ways)):
            op = ops[owner]
            if take:
                take()
            start = perf_counter_ns()
            for _ in range(batch):
                y = op(x)
            elapsed = perf_counter_ns() - start
            block = dict(ns=elapsed)
            if take:
                block.update(take())
            check(owner, y)
            if owner in ("serial", "parked", "coils") and "serial" in ways:
                if baseline is None:
                    baseline = y.clone()
                elif not torch.equal(y, baseline):
                    raise ArithmeticError("ordered coil output changed")
            if i:
                runs[owner].append(block)
    if any(not torch.equal(a, b) for a, b in zip(keep, (maps, mask, x), strict=True)):
        raise RuntimeError("modified inputs")
    return dict(
        shape=shape,
        coils=coils,
        seed=seed,
        repeat=repeat,
        errors=errors,
        plans=ways,
        runs=runs,
    )


def environment(compiler):
    import torch
    from mrlang import _composed, _packed, _runtime, _wisdom

    torch.set_num_threads(4)
    if torch.get_num_threads() != 4 or not _runtime.threads_attached() or _wisdom.on():
        raise ValueError("four attached CPU workers and wisdom off required")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) not in (2, 4):
        raise ValueError("use a two- or four-CPU affinity mask")
    lib = _runtime.cpu_lines()
    check_library(_composed._library(torch.device("cpu")), lib)
    take = counters(lib)
    meta = dict(
        cpus=cpus,
        library=_packed.content(Path(lib._name)),
        runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
        compiler=compiler,
        torch=str(torch.__version__),
        fft=_runtime.fft_library(),
        wait=os.environ.get("OMP_WAIT_POLICY"),
    )
    return meta, take


def collect(repeat, compiler, selector=pair, batch=BATCH):
    import torch

    meta, take = environment(compiler)
    meta.update(batch=batch, probe=bool(take))
    with torch.no_grad():
        for case in cases(repeat):
            print(
                json.dumps(
                    dict(**meta, **capture(*case, repeat, take, selector, batch)),
                    allow_nan=False,
                ),
                flush=True,
            )


def validate(row, owners=OWNERS, selector=pair, batch=BATCH):
    """Reject partial runs and impossible timing or accounting data."""
    probe = row["probe"]
    plans = row["plans"]
    if (
        set(plans) != set(owners)
        or selector(
            dict(
                selected=plans["coils"]["name"],
                decision="formula",
                candidates=list(plans.values()),
            )
        )
        != plans
    ):
        raise ValueError("unmatched plans")
    if (
        set(row["runs"]) != set(owners)
        or set(row["errors"]) != set(owners)
        or row["batch"] != batch
    ):
        raise ValueError("missing owner or different batch")
    for owner in owners:
        err = row["errors"][owner]
        if type(err) not in (int, float) or not 0 <= err < 2e-5:
            raise ValueError("invalid result")
        blocks = row["runs"][owner]
        if len(blocks) != BLOCKS:
            raise ValueError("incomplete timing")
        for b in blocks:
            if (
                set(b) != ({"ns", *KEYS} if probe else {"ns"})
                or any(not integer(v) or v < 0 for v in b.values())
                or not b["ns"]
            ):
                raise ValueError("invalid counters")
            if not probe:
                continue
            if not (
                0 < b["region_ns"] <= b["ns"]
                and 0 < b["busy_ns"] <= 4 * b["region_ns"]
                and b["wait_ns"] <= b["busy_ns"]
            ):
                raise ValueError("inconsistent time spans")
            if not (
                0 < b["regions"] <= b["callbacks"]
                and b["stalls"] <= b["checks"]
                and bool(b["stalls"]) == bool(b["wait_ns"])
                and bool(b["checks"]) == (owner != "passes")
            ):
                raise ValueError("inconsistent worker accounting")
            volume = math.prod(row["shape"]) * row["coils"] * batch
            if (
                b["fft_bytes"] < 32 * volume
                or not b["transforms"]
                or not b["scratch_requested"]
            ):
                raise ValueError("incomplete FFT or scratch trace")


def summary(pairs):
    def ratio(row):
        return median(b["ns"] for b in row["runs"]["passes"]) / median(
            b["ns"] for b in row["runs"]["coils"]
        )

    clean, trace = zip(*pairs, strict=True)
    stats = dict(
        pairs=len(pairs),
        pass_ratio=median(map(ratio, clean)),
        pass_wins=sum(ratio(r) < 0.95 for r in clean),
        pass_losses=sum(ratio(r) > 1.05 for r in clean),
        traced_ratio=median(map(ratio, trace)),
    )
    for owner in OWNERS:
        blocks = [b for row in trace for b in row["runs"][owner]]

        def per_op(key, blocks=blocks):
            return sum(b[key] for b in blocks) / (BATCH * len(blocks))

        stats[owner] = dict(
            calls=per_op("transforms"),
            fft_bytes=per_op("fft_bytes"),
            scratch_requested=per_op("scratch_requested"),
            regions=per_op("regions"),
            callbacks=per_op("callbacks"),
            wait_share=median(b["wait_ns"] / b["busy_ns"] for b in blocks),
            busy_share=median(b["busy_ns"] / (4 * b["region_ns"]) for b in blocks),
        )
    return stats


def report(rows):
    if len({(r["runtime"], r["torch"], r["fft"], r["wait"]) for r in rows}) != 1:
        raise ValueError("mixed or missing runtime")
    groups = {}
    builds = {}
    for row in rows:
        validate(row)
        tag = row["compiler"], row["probe"]
        if (
            not isinstance(row["probe"], bool)
            or not row["library"]
            or builds.setdefault(tag, row["library"]) != row["library"]
        ):
            raise ValueError("inconsistent build")
        key = (*tag, tuple(row["cpus"]), row["repeat"])
        groups.setdefault(key, []).append(row)
    if len(groups) != 16 or len(set(builds.values())) != 4:
        raise ValueError("incomplete control set")
    results = {}
    for n in (2, 4):
        pairs = []
        for compiler in ("g++", "clang++"):
            for repeat in (0, 1):
                both = []
                for probe in (False, True):
                    sub = groups.get((compiler, probe, tuple(range(n)), repeat), [])
                    if [
                        (tuple(r["shape"]), r["coils"], r["seed"]) for r in sub
                    ] != cases(repeat):
                        raise ValueError("incomplete or misordered inputs")
                    both.append(sub)
                for a, b in zip(*both, strict=True):
                    if a["plans"] != b["plans"]:
                        raise ValueError("different control graph")
                    pairs.append((a, b))
        for dim in (2, 3):
            results[f"{n} CPUs {dim}D"] = summary(
                [p for p in pairs if len(p[0]["shape"]) == dim]
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--compiler", choices=("clang++", "g++"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.repeat is None and args.compiler is None:
        archive = args.archive or DATA / "cpu-waits.jsonl"
        print(
            json.dumps(
                report([json.loads(line) for line in archive.read_text().splitlines()]),
                indent=2,
                allow_nan=False,
            )
        )
    elif args.repeat is None or args.compiler is None or args.archive is not None:
        parser.error("collection needs --compiler and --repeat only")
    else:
        collect(args.repeat, args.compiler)
