"""Fresh-process device observations for #173.04 and #173.05.

Run from a checkout with src and src/tests on PYTHONPATH. Timings include
the independent reference, copies and assertions. Use them to reproduce a
failure or estimate replay cost, never as kernel latency.
"""

import argparse
import contextlib
import hashlib
import io
import json
import resource
import subprocess
import time
from pathlib import Path

import test_cpu_moment_reference as moments
import test_cpu_transform_envelope as transforms
import torch
from mrlang import _runtime


def transforms_and_ridge(device):
    for shape in [(5, 7), (4, 5, 6)]:
        for tol in (None, 1e-3, 1e-6):
            transforms.test_transform_envelope(shape, tol, "torch", device)
    for lam in (0.1, 2.0):
        for tol, over in [(1e-3, 1.25), (1e-6, 2.0)]:
            transforms.test_reconstruction_residual(lam, tol, over, device)


def sources_and_responses(device):
    for joint in (False, True):
        for centred in (False, True):
            for offset, scale in [(0.0, 1.0), (1024.0, 0.25), (0.0, 2.0**40)]:
                moments.test_moments(joint, centred, offset, scale, device)
        moments.test_same_data_calibration(joint, device)
    for axis in (None, 0, 1, 2, 3):
        for dtype in (torch.float32, torch.complex64):
            moments.test_absolute_places(axis, dtype, device)
    for dtype in (torch.float32, torch.float64):
        moments.test_coupled_response(dtype, device)


def replay(case, device, repeat):
    if not __debug__ or repeat < 1:
        raise ValueError("assertions and at least one warm replay required")
    card = device == "cuda"
    if card and not torch.cuda.is_available():
        raise RuntimeError("no physical CUDA device")
    run, library = {
        "transforms": (transforms_and_ridge, _runtime.nufft_library),
        "sources": (sources_and_responses, _runtime.moments_library),
    }[case]
    lib = library(device)
    if lib is None:
        raise RuntimeError(f"missing {device} library for {case}")
    path = Path(lib._name)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(
        case=case,
        device=device,
        torch=str(torch.__version__),
        library=str(path),
        sha256=digest,
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip(),
    )
    if card:
        info.update(
            target=str(torch.cuda.get_device_properties(torch.cuda.current_device())),
            cuda=torch.version.cuda,
        )
    for i in range(repeat + 1):
        output = io.StringIO()
        record = dict(info, iteration=i, cold=i == 0)
        try:
            if card:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                record["before_bytes"] = torch.cuda.memory_allocated()
            start = time.perf_counter()
            with contextlib.redirect_stdout(output):
                run(device)
            if card:
                torch.cuda.synchronize()
                record.update(
                    allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                )
            record.update(
                seconds=time.perf_counter() - start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                passed=True,
            )
        except BaseException as exc:
            record.update(passed=False, error=repr(exc))
            raise
        finally:
            record["comparisons"] = output.getvalue().splitlines()
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("sources", "transforms"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--repeat", type=int, default=5)
    options = parser.parse_args()
    replay(options.case, options.device, options.repeat)
