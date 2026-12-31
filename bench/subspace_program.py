"""Public CPU precision planning on the exponential-decay development problem."""

import json

import mrlang as mr
import torch

from .subspace_arithmetic import phantom


def example(k, rank, n, *, paired, cap, tile):
    w, x, _, _ = phantom(k, rank, n)
    op = mr.Mix(w, x.shape)
    if paired:
        op = mr.Mix(w.T.contiguous(), (rank, n)) @ op
    ref = mr.plan_precision(op, expected_uses=1).operator(x)
    policy = mr.PrecisionPolicy(max_output_error=0.03 * float(ref.cdouble().norm()))
    plan = mr.tune_subspace(
        op, x, policy=policy, max_bytes=cap, tiles=(tile,), samples=5, expected_uses=64
    )
    y, checked = policy.check(plan, x, reference=ref)
    assert checked["fallback"] is None
    return dict(
        shape=[k, rank, n],
        paired=paired,
        relative=float((y.cdouble() - ref).norm() / ref.cdouble().norm()),
        report=plan.report,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for k, r, n, pair, budget, tile in [
        (64, 8, 4096, False, None, 128),
        (64, 8, 4096, True, None, 128),
        (128, 64, 100, False, 20000, 4),
        (128, 64, 100, False, 14000, 4),
        (128, 64, 100, True, 36000, 2),
    ]:
        print(
            json.dumps(
                example(k, r, n, paired=pair, cap=budget, tile=tile), allow_nan=False
            ),
            flush=True,
        )
