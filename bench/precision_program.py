"""Reproduce the CPU precision choice with a generated input and no trial cache."""

import json
import statistics
import sys

import mrlang as mr
import torch


def main():
    g = torch.Generator().manual_seed(968)
    w = torch.rand(15, 12, 67, 71, generator=g) / 4
    x = torch.randn(12, 67, 71, generator=g, dtype=torch.complex64)
    op = mr.Mix(w, x.shape)
    ref = torch.einsum("mkhw,khw->mhw", w.cdouble(), x.cdouble())
    for allowance, cap in [(0, None), (0.1, None), (0.1, 1100000)]:
        plan = mr.tune_precision(
            op,
            x,
            max_error=allowance,
            max_bytes=cap,
            tiles=(128, 257),
            expected_uses=64,
            samples=7,
        )
        report = plan.report
        error = float((ref - plan(x).cdouble()).norm() / x.norm())
        assert error <= plan.error_bound + 1e-6
        print(json.dumps({"error": error, **report}, allow_nan=False))
        for i, row in enumerate(report["candidates"]):
            if "refusal" in row:
                continue
            (operand,) = row["operands"]
            print(
                "*" if i == report["selected"] else "-",
                operand["storage"],
                row["tile"],
                operand["scaling"],
                row["retained_bytes"] + row["workspace_bytes"],
                round(row["setup_ns"] / 1e6, 3),
                round(statistics.median(row["samples_ns"]) / 1e6, 3),
                error,
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
