"""CPU development check of generated normal products with two map precisions.

Only calls the general passes. Orders the runs in alternating pairs, excludes
setup and validation from timing and checks both products against one target.
Run in a fresh process with a fixed CPU affinity and the CPU lines library.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns

import mrlang as mr
import torch
from mrlang import _composed, _runtime


def reference(maps, mask, x):
    def transform(v, fn):
        dims = (-2, -1)
        v = torch.fft.ifftshift(v, dim=dims)
        return torch.fft.fftshift(fn(v, dim=dims, norm="ortho"), dim=dims)

    coils = maps.cdouble()
    y = transform(coils * x.cdouble(), torch.fft.fft2)
    return (coils.conj() * transform(y * mask, torch.fft.ifft2)).sum(0)


def candidates(maps, mask, storage):
    op = mr.Sense(maps, mask=mask, storage=storage).N
    ways = _composed.ways(op, maps.device, lacking=False)
    if not ways:
        raise RuntimeError("no generated CPU pass")
    return op, ways


def prepare(maps, mask, storage, name):
    op, ways = candidates(maps, mask, storage)
    if name is None:
        name = next(iter(ways))
    if name not in ways:
        raise RuntimeError(f"unavailable matched schedule {name}")
    way = ways[name]
    held = _composed._arrays(way._held, "cpu")
    states = {
        w.untyped_storage().data_ptr(): w.untyped_storage().nbytes() for w in held
    }
    weight = op._factors()[-1].weights
    if weight.dtype != storage or weight.untyped_storage().data_ptr() not in states:
        raise ValueError("the pass did not retain the requested map representation")
    return way, name, sum(states.values()), 8 * way.work


def compare(
    maps,
    mask,
    x,
    *,
    rounds,
    repeats,
    tolerance,
    budget,
    matched_values=False,
    name=None,
):
    target = reference(maps, mask, x)
    widened = torch.view_as_complex(torch.view_as_real(maps).bfloat16().float())
    rounded = reference(widened, mask, x)
    # Isolate storage and execution while retaining the original accuracy gate.
    full = widened if matched_values else maps
    full_reference = rounded if matched_values else target
    size = target.norm()
    calls, metrics, samples = [], [], [[], []]
    for dtype, values, expected in [
        (torch.complex64, full, full_reference),
        (torch.bfloat16, maps, rounded),
    ]:
        way, name, held, work = prepare(values, mask, dtype, name)
        out = torch.empty_like(x)
        modeled = held + work + x.nbytes + out.nbytes
        if modeled > budget:
            raise MemoryError(f"pass needs {modeled} modeled bytes")
        way._apply_native(x, out)
        error = float((out - target).norm() / size)
        arithmetic = float((out - expected).norm() / expected.norm())
        if not (error <= tolerance and arithmetic <= 2e-5):
            raise ArithmeticError(f"original {error:g}, stored {arithmetic:g}")
        # Keep distinct output buffers. Compare the last call as well.
        calls.append((way, out, out.clone()))
        metrics.append(
            dict(
                storage=str(dtype),
                held=held,
                workspace=work,
                modeled=modeled,
                original=error,
                stored=arithmetic,
            )
        )

    cpu_samples = [[], []]
    for step in range(rounds):
        for i in (0, 1) if step % 2 == 0 else (1, 0):
            way, out, _ = calls[i]
            # Diagnostic only. Wall time remains the speed gate.
            cpu = thread_time_ns()
            start = perf_counter_ns()
            for _ in range(repeats):
                way._apply_native(x, out)
            elapsed = perf_counter_ns() - start
            cpu_samples[i].append((thread_time_ns() - cpu) / (1e6 * repeats))
            samples[i].append(elapsed / (1e6 * repeats))
    for (_, out, first), row, times, cpu_times in zip(
        calls, metrics, samples, cpu_samples, strict=True
    ):
        torch.testing.assert_close(out, first, atol=0, rtol=0)
        row.update(ms=median(times), samples_ms=times, caller_cpu_ms=cpu_times)
    return dict(
        schedule=name,
        matched_values=matched_values,
        results=metrics,
        ratio=metrics[1]["ms"] / metrics[0]["ms"],
        bf16_wins=sum(b < a for a, b in zip(*samples, strict=True)),
    )


def schedules(maps, mask, order):
    if order == "first":
        return [None]
    if order not in ("all", "reverse"):
        raise ValueError(f"unknown schedule order {order}")
    # Discard the enumeration before timing. Each comparison builds its own
    # pair and checks that both plans retain the requested representation.
    names = list(candidates(maps, mask, torch.complex64)[1])
    other = set(candidates(maps, mask, torch.bfloat16)[1])
    if set(names) != other:
        raise RuntimeError(f"unmatched CPU schedules {set(names) ^ other}")
    return names if order == "all" else names[::-1]


def run(n, rounds, repeats, tolerance, budget, matched_values=False, order="first"):
    if n < 4 or n % 2 or min(rounds, repeats, budget) < 1 or rounds % 2:
        raise ValueError(
            "need an even size >=4, positive even rounds, repeats and budget"
        )
    if not 0 < tolerance < 1:
        raise ValueError("need a relative tolerance in (0,1)")
    library = _runtime.cpu_lines()
    if library is None:
        raise RuntimeError("CPU lines library unavailable")
    digest = hashlib.sha256(Path(library._name).read_bytes()).hexdigest()
    rng = torch.Generator().manual_seed(254)
    maps = torch.randn(8, n, n, generator=rng, dtype=torch.complex64)
    x = torch.randn(n, n, generator=rng, dtype=torch.complex64)
    j = torch.arange(n)
    grid = (j[:, None] % 2 == 0) & (j % 2 == 1)
    patterns = {
        "lines": (j % 2 == 0).expand(n, n),
        "grid": grid,
        "complement": ~grid,
        "irregular": torch.rand(n, n, generator=rng) < 0.4,
    }
    for kind, mask in patterns.items():
        for name in schedules(maps, mask, order):
            row = compare(
                maps,
                mask,
                x,
                rounds=rounds,
                repeats=repeats,
                tolerance=tolerance,
                budget=budget,
                matched_values=matched_values,
                name=name,
            )
            yield dict(
                kind=kind,
                order=order,
                lines_sha256=digest,
                runtime_cpu_level=_runtime.cpu_level(),
                torch_threads=torch.get_num_threads(),
                n=n,
                budget=budget,
                tolerance=tolerance,
                rounds=rounds,
                repeats=repeats,
                **row,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--budget", type=int, default=8 << 20)
    parser.add_argument(
        "--matched-values",
        action="store_true",
        help="use BF16-rounded maps in the FP32 control, still check original accuracy",
    )
    parser.add_argument(
        "--order",
        choices=("first", "all", "reverse"),
        default="first",
        help="time first or all schedules in listing or reverse order",
    )
    parser.add_argument(
        "--max-ratio",
        type=float,
        help="fail if any BF16/FP32 median ratio exceeds this value",
    )
    options = vars(parser.parse_args())
    limit = options.pop("max_ratio")
    if limit is not None and not (math.isfinite(limit) and limit > 0):
        parser.error("--max-ratio must be positive and finite")
    torch.set_num_threads(1)
    missed = []
    for result in run(**options):
        if limit is not None and result["ratio"] > limit:
            missed.append(
                result["kind"]
                if result["order"] == "first"
                else f"{result['kind']} ({result['schedule']})"
            )
        print(json.dumps(result, allow_nan=False), flush=True)
    if missed:
        raise SystemExit(f"BF16/FP32 ratio exceeded {limit} for {', '.join(missed)}")
