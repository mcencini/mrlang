"""Diagnose public coil normal reuse with and without tensor version counters.

Run from the repo root with python -m bench.check_inference_normal.
A stale result exits nonzero, including the unsupported inference-map edits.
This CPU diagnostic is independent of trials.
"""

import itertools
import json

import mrlang as mr
import torch


def check(inference_maps, inference_build, inference_call):
    """Vary tensor creation independently of operator creation and evaluation."""
    with torch.inference_mode(inference_maps):
        maps = torch.ones(3, 6, 8, dtype=torch.complex64)
    x = torch.ones(6, 8, dtype=maps.dtype)
    with torch.inference_mode(inference_build):
        op = mr.Coils(maps, x.shape)
        retained = {"normal": op.N, "product": op.H @ op}
    with torch.inference_mode(inference_call):
        for n in retained.values():
            torch.testing.assert_close(n(x), 3 * x)
    with torch.inference_mode():
        maps[0].mul_(2)
    with torch.inference_mode(inference_call):
        expected = maps.cdouble().abs().square().sum(0) * x.cdouble()
        fresh = mr.Coils(maps, x.shape)
        torch.testing.assert_close(fresh.N(x).cdouble(), expected)
        torch.testing.assert_close(op(x), maps * x)
        errors = {
            key: float((n(x) - expected).abs().max())
            for key, n in dict(retained, reacquired=op.N).items()
        }
    return {
        "inference_maps": maps.is_inference(),
        "supports_in_place_updates": not maps.is_inference(),
        "inference_build": inference_build,
        "inference_call": inference_call,
        "max_abs_error": errors,
    }


def main():
    failed = False
    for case in itertools.product((False, True), repeat=3):
        row = check(*case)
        print(json.dumps(row, allow_nan=False))
        failed |= any(row["max_abs_error"].values())
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
