"""Private search on a separable *normal*, never a general 3D FFT."""

import argparse
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench.schedule_cpu_routes import _reference
from bench.schedule_regret import _median
from bench.schedule_score import DATA

# Lowercase reconstructs the sensitivity map and rebinds the plan per call.
# Uppercase retains the map and bound handle between calls.
OPTIONS = tuple("".join(p) for p in product("PKpk", repeat=2))


def split(shape, mask_shape):
    if len(shape) != 3 or tuple(mask_shape) != tuple(shape[1:]) or shape[0] < 2:
        raise ValueError("two slabs require a mask shared by every kz plane")
    return ((shape[0] + 1) // 2, shape[0] // 2)


def price(row, code):
    """Logical resident maps plus largest transient slab, excluding I/O."""
    if code not in OPTIONS:
        raise ValueError("unknown slab choices")
    retained = peak = 0
    for part, mode in zip(row["parts"], code, strict=True):
        maps = part["image_bytes"] * row["coils"]
        keep = mode.isupper()
        retained += maps if keep else 0
        workspace = part[mode.upper()]["work_bytes"]
        peak = max(peak, part["image_bytes"] + workspace + (0 if keep else maps))
    return retained, retained + peak


def collect(shape, seed):
    import mrlang as mr
    import torch
    from mrlang import _composed, _packed, _runtime, _wisdom

    if _wisdom.on() or _runtime.jit_enabled() or torch.get_num_threads() != 1:
        raise ValueError("use one CPU worker, JIT and wisdom disabled")
    gen = torch.Generator().manual_seed(seed)
    d = torch.device("cpu")

    def rand(*dims):
        return torch.randn(*dims, dtype=torch.complex64, generator=gen)

    base = rand(4, *shape[1:])
    mod = rand(*shape)
    mask = torch.rand(shape[1:], generator=gen)
    x = [rand(*shape) for _ in range(2)]
    initial = [v.clone() for v in (base, mod, mask, *x)]
    sizes = split(shape, mask.shape)
    slices = (slice(0, sizes[0]), slice(sizes[0], sum(sizes)))
    whole = (base[:, None] * mod).cdouble()
    refs = [_reference("normal", whole, mask.double(), v.cdouble()) for v in x]
    del whole

    def normal(s):
        return mr.Sense(base[:, None] * mod[s], mask=mask).N

    parts = []
    discovery = perf_counter_ns()
    for s in slices:
        names = _composed.told(normal(s), d)["candidates"]
        eligible = [c for c in names if c["state"] == "eligible"]
        passes = [
            c
            for c in eligible
            if c["name"].endswith(" / passes")
            and " inner " in c["name"]
            and "line0" not in c["name"]
        ]
        kernels = [c for c in eligible if c["name"] == _composed.PARTS]
        if len(passes) != 1 or len(kernels) != 1:
            raise ValueError("need a unique in-plane pass and separate kernels")
        parts.append(dict(image_bytes=mod[s].nbytes, P=passes[0], K=kernels[0]))
    discovery = perf_counter_ns() - discovery

    def bind(i, mode):
        op = normal(slices[i])
        _composed.force(op, d, parts[i][mode.upper()]["name"])
        return op, op._kept["composed", d]

    def apply(i, mode, kept, v):
        op, handle = kept if kept is not None else bind(i, mode)
        y = op(v)
        if (
            op._kept["composed", d] is not handle
            or op._kept["choice", d]
            != dict(selected=parts[i][mode.upper()]["name"], decision="forced")
            or (handle is None) != (mode.upper() == "K")
        ):
            raise RuntimeError("unexpected execution plan")
        return y

    runs = {}
    for code in random.Random(seed).sample(OPTIONS, len(OPTIONS)):
        start = perf_counter_ns()
        held = [bind(i, k) if k.isupper() else None for i, k in enumerate(code)]
        setup = perf_counter_ns() - start
        times = []
        worst = 0.0
        for j in range(7):
            v = x[j % 2]
            start = perf_counter_ns()
            out = torch.empty_like(v)
            for i, s in enumerate(slices):
                out[s] = apply(i, code[i], held[i], v[s])
            times.append(perf_counter_ns() - start)
            ref = refs[j % 2]
            err = float((out.cdouble() - ref).abs().max() / ref.abs().max())
            if not err < 2e-5:
                raise ArithmeticError((code, err))
            worst = max(err, worst)
            del out
        runs[code] = dict(setup_ns=setup, times_ns=times, error=worst)
        del held
    if any(
        not torch.equal(a, b)
        for a, b in zip(initial, (base, mod, mask, *x), strict=True)
    ):
        raise ValueError("unexpected input mutation")
    return dict(
        shape=shape,
        seed=seed,
        coils=len(base),
        parts=parts,
        runs=runs,
        discovery_ns=discovery,
        torch=str(torch.__version__),
        fft=_runtime.fft_library(),
        library=_packed.content(Path(_runtime.cpu_lines()._name)),
        runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
    )


def replay(row):
    if set(row["runs"]) != set(OPTIONS) or len(row["parts"]) != 2:
        raise ValueError("incomplete search")
    shape = row["shape"]
    for part, size in zip(row["parts"], split(shape, shape[1:]), strict=True):
        image_bytes = 8 * size * math.prod(shape[1:])
        if (
            part["image_bytes"] != image_bytes
            or any(part[key]["state"] != "eligible" for key in ("P", "K"))
            or not part["P"]["name"].endswith(" / passes")
            or "line0" in part["P"]["name"]
            or part["K"]["name"] != "kernels"
            or part["P"]["work_bytes"] != image_bytes
            or part["K"]["work_bytes"] != 2 * image_bytes * row["coils"]
        ):
            raise ValueError("unmatched slab or cost")
    for run in row["runs"].values():
        _median(run["times_ns"])
        if (
            not 0 <= run["error"] < 2e-5
            or len(run["times_ns"]) != 7
            or run["setup_ns"] <= 0
        ):
            raise ValueError("invalid replay")
    scores = {k: median(r["times_ns"][1:4]) for k, r in row["runs"].items()}
    times = {k: median(r["times_ns"][4:]) for k, r in row["runs"].items()}
    prices = {k: price(row, k)[1] for k in OPTIONS}
    out = {}
    for limit in sorted({v - d for v in prices.values() for d in (0, 1)}):
        valid = [k for k in OPTIONS if prices[k] <= limit]
        if not valid:
            out[limit] = None
            continue
        best = min(valid, key=times.get)
        # One representative per route sequence, retaining as many bytes
        # of reusable map storage as the current allowance permits.
        candidates = []
        for pair in ("PP", "PK", "KP", "KK"):
            group = [k for k in valid if k.upper() == pair]
            if group:
                candidates.append(max(group, key=lambda k: price(row, k)[0]))
        selected = min(candidates, key=scores.get)
        out[limit] = dict(
            eligible=len(valid),
            shortlist=candidates,
            best=best,
            selected=selected,
            ratio=times[selected] / times[best],
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        import torch

        torch.set_num_threads(1)
        with torch.no_grad():
            for seed, shape in enumerate(((3, 20, 24), (4, 24, 32)), 9800):
                print(json.dumps(collect(shape, seed), allow_nan=False), flush=True)
    else:
        for line in (DATA / "cpu-slabs.jsonl").read_text().splitlines():
            print(json.dumps(replay(json.loads(line))))
