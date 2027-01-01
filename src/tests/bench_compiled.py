"""One patch of a denoiser by plain PyTorch, with mrlang's fused steps, and compiled by
``torch.compile``: milliseconds forward, and forward with the gradient.

    python src/tests/bench_compiled.py [cpu|cuda] [patch=32] [profile=1]
    python src/tests/bench_compiled.py cuda reductions=1 patch=16

``profile=1`` prints which operations take a card's time instead.  ``torch.compile``
needs a C++ compiler on the CPU.
"""

import sys
import time
import warnings

import mrlang as mr
import torch
from mrlang._networks import fused

DEVICE = "cuda" if "cuda" in sys.argv else "cpu"
GIVEN = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
PATCH = int(GIVEN.get("patch", 32))


def clock(run, times: int) -> float:
    """The median, after two calls that are not counted."""
    taken = []
    for _ in range(times + 2):
        start = time.perf_counter()
        run()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        taken.append(1e3 * (time.perf_counter() - start))
    return sorted(taken[2:])[times // 2]


def seen(name: str, run) -> None:
    for _ in range(3):
        run()
    kinds = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[kinds.CPU, kinds.CUDA]) as profile:
        for _ in range(5):
            run()
        torch.cuda.synchronize()
    print(f"\n{name}, five times")
    order = "self_device_time_total"
    print(profile.key_averages().table(sort_by=order, row_limit=22, max_name_column_width=70))  # fmt: skip # noqa: E501


def reductions(dtype):
    """Same normalization, local attention and pullback with and without capture."""
    from mrlang._runtime import network_library

    if network_library(DEVICE) is None:
        raise RuntimeError("comparison requires the native network library")
    torch.manual_seed(151)
    shape = (PATCH, PATCH + 1, PATCH + 2)

    def arg(*size):
        return torch.randn(*size, device=DEVICE, dtype=dtype, requires_grad=True)

    def block(x, k, v, bias):
        h = mr.nets.group_norm_silu(x, 4)
        q = h.movedim(1, -1).unflatten(-1, (2, 8)).movedim(-2, 1)
        return mr.nets.neighborhood_attention3d(q, k, v, 3, bias)

    args = (
        arg(1, *shape, 16).movedim(-1, 1),
        arg(1, 2, *shape, 8),
        arg(1, 2, *shape, 8),
        arg(2, 27),
    )
    cot = torch.randn_like(args[1])
    for name, run in (
        ("eager", block),
        ("compiled", torch.compile(block, fullgraph=True)),
    ):

        def step(run=run):
            out = run(*args)
            return (out.detach(), *torch.autograd.grad(out, args, cot))

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        values = tuple(t.float().cpu() for t in step())
        cold = time.perf_counter() - start
        if name == "eager":
            reference = values
        errors = [
            float((t - r).norm() / r.norm().clamp_min(1e-20))
            for t, r in zip(values, reference, strict=True)
        ]
        if not all(e < (0.03 if dtype == torch.bfloat16 else 1e-4) for e in errors):
            raise RuntimeError(f"mismatched output or gradient: {errors}")
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ms = clock(step, 7)
        peak = torch.cuda.max_memory_allocated() if DEVICE == "cuda" else None
        print(
            name,
            dtype,
            shape,
            "cold_s",
            cold,
            "warm_ms",
            ms,
            "peak_allocated_bytes",
            peak,
            "relative_errors",
            errors,
            flush=True,
        )


def main() -> None:
    if "reductions" in GIVEN:
        for dtype in (torch.float32, torch.bfloat16):
            reductions(dtype)
        return
    warnings.simplefilter("ignore")
    layout = torch.channels_last_3d
    x = torch.randn(1, 2, PATCH, PATCH, PATCH, device=DEVICE).to(memory_format=layout)
    level = torch.tensor([0.05], device=DEVICE)
    print("| network | type | plain | mrlang | torch.compile | to compile, s |")
    print("|---|---|---|---|---|---|")
    for make, given in ((mr.nets.UNet, ()), (mr.nets.DRUNet, (level,))):
        net = make(2).to(DEVICE, memory_format=layout)
        for half in (False, True):

            def cast(half=half):
                return torch.autocast(DEVICE, torch.bfloat16, enabled=half)

            def plain(run=net, given=given, cast=cast):
                with cast():
                    return run(x, *given)

            def ours(plain=plain):
                with fused():
                    return plain()

            compiled = torch.compile(net)
            if "profile" in GIVEN:
                if half and not given:
                    for name, run in (("mrlang", ours), ("torch.compile", lambda c=compiled: plain(c))):  # fmt: skip # noqa: E501
                        with torch.no_grad():
                            seen(f"{name}, forward", run)
                        seen(f"{name}, with the gradient", lambda run=run: run().float().sum().backward())  # fmt: skip # noqa: E501
                continue
            start = time.perf_counter()
            with torch.no_grad():
                plain(compiled)
            compiling = time.perf_counter() - start
            row = []
            for run in (plain, ours, lambda run=plain, c=compiled: run(c)):
                with torch.no_grad():
                    ahead = clock(run, 7)
                both = clock(lambda run=run: run().float().sum().backward(), 3)
                row.append(f"{ahead:.0f} / {both:.0f}")
            kind = "bfloat16" if half else "float32"
            print(f"| {make.__name__} | {kind} | {' | '.join(row)} | {compiling:.0f} |")


if __name__ == "__main__":
    main()
