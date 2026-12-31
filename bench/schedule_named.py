"""Measure development products through the processor ways-by-name API."""

import argparse
import ctypes
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from bench.schedule_experiment import evaluate_native
from bench.schedule_experiment import measure as time_rounds
from bench.schedule_trace import decision


@contextmanager
def library(path):
    import torch
    from mrlang import _composed, _packed, _runtime

    runtime = _runtime.runtime("cpu")
    if not hasattr(_composed, "ways"):
        raise RuntimeError("requires a build with _composed.ways")
    if torch.get_num_threads() > 1 and not _runtime.threads_attached():
        raise RuntimeError("native CPU workers are not attached")
    lib = _composed._entries(ctypes.CDLL(str(Path(path).resolve())))
    with patch.object(_composed, "_library", return_value=lib):
        yield dict(
            probe=_packed.content(Path(lib._name)),
            runtime=_packed.content(Path(runtime._name)),
            threads=torch.get_num_threads(),
            torch=torch.__version__,
            fft=_runtime.fft_library(),
            precision="complex64",
        )


def metadata(plan):
    return dict(
        parts=plan.parts,
        passes=plan.passes,
        launches=plan.launches,
        moved_bytes=plan.moved,
        work_bytes=8 * plan.work,
    )


def measure(op, x, before, want, case, repeats, order_seed, *, automatic=False):
    import torch
    from mrlang import _composed

    if (
        x.device.type != "cpu"
        or x.dtype != torch.complex64
        or want.dtype != torch.complex128
    ):
        raise ValueError("expected complex64 CPU input and complex128 reference")
    listed = _composed.ways(op, x.device)
    plans = {k: v for k, v in listed.items() if not isinstance(v, str)}
    refused = {k: v for k, v in listed.items() if isinstance(v, str)}
    if not plans:
        raise RuntimeError((case, refused))
    default = _composed.composed(op, x.device)
    if isinstance(default, str) or (
        not automatic and metadata(default) != metadata(next(iter(plans.values())))
    ):
        raise RuntimeError("default disagrees with enumeration")
    errors = {}

    def check(name, got, expected=want):
        err = float((got - expected).abs().max() / expected.abs().max())
        if not err < 2e-5:
            raise ArithmeticError((case, name, err))
        return err

    for name, plan in plans.items():
        forced = _composed.composed(op, x.device, way=name)
        if (
            plan.way != name
            or isinstance(forced, str)
            or metadata(forced) != metadata(plan)
        ):
            raise RuntimeError(("named plan mismatch", name))
        errors[name] = max(
            check(
                name,
                p._apply_native(x.clone(), before.clone(), add=add),
                want + before if add else want,
            )
            for p in (forced, plan)
            for add in (False, True)
        )
    row = dict(
        case=case,
        parent="cpu",
        level="plan",
        decision="formula",
        selected=next(iter(plans)),
        trial_ms={},
        skip_reason="native rules",
        wrong_results={},
        refused=refused,
        candidates=[
            dict(name=k, state="eligible", image_error=errors[k], **metadata(v))
            for k, v in plans.items()
        ],
    )
    out = torch.empty_like(before)

    def prepare(name):
        plan = plans[name]
        return dict(
            row, decision="forced", selected=plan.way
        ), lambda: plan._apply_native(x, out)

    if automatic:
        # The first listed name can lose grouping state from default setup.
        # Interleave a separate unforced control, outside the named oracle.
        auto_error = max(
            check(
                "automatic",
                default._apply_native(x.clone(), before.clone(), add=add),
                want + before if add else want,
            )
            for add in (False, True)
        )

        def activate(name):
            if name == "automatic":
                return lambda: default._apply_native(x, out)
            if plans[name].way != name:
                raise RuntimeError("changed named handle")
            return prepare(name)[1]

        samples = time_rounds(
            [*plans, "automatic"],
            activate=activate,
            check=check,
            synchronize=lambda: None,
            repeats=repeats,
            seed=order_seed,
        )
        row["automatic"] = dict(
            metadata(default), image_error=auto_error, ms=samples.pop("automatic")
        )
        row["skip_reason"] = "first listed way"
        decision(row, samples)
        return dict(row, evaluation_ms=samples)
    return evaluate_native(
        row,
        prepare,
        check=check,
        synchronize=lambda: None,
        repeats=repeats,
        seed=order_seed,
    )


if __name__ == "__main__":
    import torch

    from bench.schedule_forced import product, ref

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1 or args.repeats < 2:
        parser.error("need products, workers and at least two rounds")
    torch.set_num_threads(args.threads)
    with library(args.library) as context:
        for seed in range(43200, 43200 + args.count):
            factors = product(seed)
            op = ref._Compose(factors[::-1], simple=True)
            gen = torch.Generator().manual_seed(seed)
            x = torch.randn(op.ishape, dtype=torch.complex64, generator=gen)
            before = torch.randn(op.oshape, dtype=x.dtype, generator=gen)
            want = x.to(torch.complex128)
            for factor in factors:
                want = ref.applied(factor, want)
            case = dict(
                context,
                seed=seed,
                order_seed=seed + args.offset,
                input=list(x.shape),
                output=list(before.shape),
            )
            row = measure(
                op,
                x,
                before,
                want,
                case,
                args.repeats,
                case["order_seed"],
                automatic=True,
            )
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
