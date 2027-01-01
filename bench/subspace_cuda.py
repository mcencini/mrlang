"""Fixed-rank CUDA temporal analysis through quantitative rate fitting.

Use python -m bench.subspace_cuda with the installed MRLang CUDA wheels.
No production dispatch is changed. See docs/design/subspace-arithmetic.md.
"""

import argparse
import json
from functools import partial

import torch

from bench.dictionary_cuda import arithmetic, contract, measured, repeated
from bench.subspace_arithmetic import (
    channels,
    complex_image,
    decision,
    errors,
    phantom,
    rate,
    tracked,
)

SHAPES = ((32, 4, 4096), (64, 8, 16384), (128, 16, 32768))
MODES = {
    "mix": None,
    "storage": None,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


class Product:
    """Real basis on both channels of a complex image. CPU widens for tests."""

    def __init__(self, weights, dtype):
        if (
            weights.ndim != 2
            or weights.dtype != torch.float32
            or tracked(weights)
            or dtype not in (torch.float32, torch.float16, torch.bfloat16)
        ):
            raise ValueError("need a fixed real FP32 basis and a floating format")
        self.rows = weights.to(dtype)
        if not self.rows.isfinite().all():
            raise ArithmeticError("basis out of range")

    def __call__(self, x):
        if (
            x.ndim != 2
            or x.dtype != torch.complex64
            or tracked(x)
            or x.device != self.rows.device
            or x.size(0) != self.rows.size(1)
            or not x.is_contiguous()
            or x.is_conj()
            or x.is_neg()
        ):
            raise ValueError("expected fixed contiguous complex64 frames")
        return complex_image(contract(self.rows, channels(x).to(self.rows.dtype)))


def prepare(mode, w, shape):
    import mrlang as mr

    if mode == "mix":
        return mr.Mix(w, shape)
    if mode == "storage":
        return mr.Mix(w, shape, storage=torch.bfloat16)
    return Product(w, MODES[mode])


def compare(frames, rank, sites, rounds, modes):
    w, x, t, truth = phantom(frames, rank, sites)
    ref = w.cdouble() @ x.cdouble()
    ref_rate = rate(w, ref, t)
    weights, data, echo = w.cuda(), x.cuda(), t.cuda()
    stats = {}
    for mode in modes:
        base = torch.cuda.memory_allocated()
        op, setup, setup_peak = measured(partial(prepare, mode, weights, x.shape))
        apply = partial(op, data)
        y, first, first_peak = measured(apply)
        accuracy = errors(w, t, truth, y.cpu(), ref, ref_rate)
        del y
        contraction, peak = repeated(apply, rounds)

        # Keep the original basis and the sensitive log-linear fit wide.
        def pipeline(apply=apply):
            return rate(weights, apply(), echo)

        fitted, first_fit, first_fit_peak = measured(pipeline)
        if not fitted.isfinite().all():
            raise ArithmeticError("nonfinite device rate fit")
        drift = float((fitted.cpu() - ref_rate).square().mean().sqrt())
        del fitted
        # Both the independent host and actual device fit must pass.
        accuracy["host_rate_drift"] = accuracy["rate_drift"]
        accuracy["device_rate_drift"] = drift
        accuracy["rate_drift"] = max(drift, accuracy["rate_drift"])
        elapsed, full_peak = repeated(pipeline, rounds)
        stats[mode] = dict(
            **accuracy,
            setup_ms=setup,
            first_ms=first,
            contraction_ms=contraction,
            first_pipeline_ms=first_fit,
            median_ms=elapsed,
            resident_before=base,
            setup_peak=setup_peak,
            first_peak=first_peak,
            contraction_peak=peak,
            first_pipeline_peak=first_fit_peak,
            pipeline_peak=full_peak,
            pack_bytes=4 * data.numel() if mode in ("fp16", "bf16") else 0,
        )
        del pipeline, apply, op
    return dict(
        frames=frames,
        rank=rank,
        sites=sites,
        rounds=rounds,
        results=stats,
        strict=decision(stats, 1e-4, 1e-4),
        relaxed=decision(stats, 0.002, 0.002),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--frames", type=int, choices=[s[0] for s in SHAPES])
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("need at least one warm call")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error("need CUDA on Ampere or newer for native BF16")
    with arithmetic(), torch.no_grad():
        for shape in SHAPES:
            if args.frames is not None and args.frames != shape[0]:
                continue
            stats = compare(*shape, args.rounds, [args.mode] if args.mode else MODES)
            stats.update(
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
            )
            print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
