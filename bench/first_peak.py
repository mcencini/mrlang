"""Measure the public first call before plan inspection (#442 and #428).

Start a new process per arm with a new MRLANG_WISDOM path. Keep the
allocation trace for workspace outside the PyTorch allocator.
"""

import argparse
import json
import os
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _choices, _wisdom

from bench.encoding_replay import measure
from bench.groups import _cplx, _lattice_of, _mask


def reference(maps, mask, x, adjoint):
    """Independent complex128 calculation, bounded to one coil at a time."""

    def centered(fn, z):
        return torch.fft.fftshift(fn(torch.fft.ifftshift(z), norm="ortho"))

    out = torch.zeros(maps.shape[1:], dtype=torch.complex128)
    for i, coil in enumerate(maps):
        c = coil.to(out.dtype)
        y = x[i].to(out.dtype) if adjoint else centered(torch.fft.fftn, x * c)
        out.add_(c.conj() * centered(torch.fft.ifftn, y * mask))
    return out


def check(case, device, n, coils, repeat):
    adjoint = case == "shifted"
    mask = _lattice_of(n, n, 2, 2, 1)[None] if adjoint else _mask(n, n, 1)
    maps = _cplx(coils, n, n, n)
    a = mr.Sense(maps.to(device), mask=mask.to(device))
    op = a.H if adjoint else a.N
    data = _cplx(*op.ishape, seed=3)
    x = data.to(device)
    trials = []
    example = _choices.example

    def observe(*args, **kwargs):
        v = example(*args, **kwargs)
        # Keep no tensors alive after a trial.
        if v is not None and v.shape == x.shape and v.dtype == x.dtype:
            trials.append(v.data_ptr() == x.data_ptr())
        return v

    if x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
    cold = []
    with patch.object(_choices, "example", observe):
        y, stats = measure(
            op,
            x,
            repeat,
            capture_first=lambda v: cold.append(v.detach().to("cpu", copy=True)),
        )
    if x.is_cuda:
        stats["added_bytes"] = [p - before for p in stats["allocated"]]
    ref = reference(maps, mask, data, adjoint)
    stats.update(
        case=case,
        side=n,
        coils=coils,
        device=str(device),
        input_bytes=x.numel() * x.element_size(),
        planes=os.getenv("MRLANG_PLANES"),
        trials_borrowed=trials,
        plan=op.plan(str(device)),
        cold_relative=float((cold[0] - ref).norm() / ref.norm()),
        relative=float((y.cpu() - ref).norm() / ref.norm()),
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("shifted", "readout"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--coils", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    if args.repeat < 1 or args.side < 4 or args.side % 4 or args.coils < 1:
        parser.error("use positive repeats, coils and a side divisible by four")
    if not _wisdom.on() or _wisdom.path().exists():
        parser.error("set MRLANG_WISDOM to a fresh, nonexistent path")
    report = check(
        args.case, torch.device(args.device), args.side, args.coils, args.repeat
    )
    print(json.dumps(report, allow_nan=False), flush=True)
    if not (report["relative"] < 1e-4 and report["cold_relative"] < 1e-4) or not all(
        report["trials_borrowed"]
    ):
        raise SystemExit("output mismatch or duplicated trial input")
    if (
        args.device == "cuda"
        and args.case == "shifted"
        and not report["trials_borrowed"]
    ):
        raise SystemExit("no full-input trial observed; cannot certify #442")


if __name__ == "__main__":
    main()
