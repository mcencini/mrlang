"""Manufactured continuum convergence separate from discrete MRI equivalence."""

import math

import mrlang as mr
import pytest
import torch
from bench_stencil_mri import make, reconstruct, reference, scene
from test_stencil import compiler  # noqa: F401

pytestmark = pytest.mark.usefixtures("compiler")


def test_laplacian_convergence():
    errors = []
    for n in (24, 48, 96):
        theta = torch.arange(n, dtype=torch.double) * (2 * math.pi / n)
        u = theta[:, None].sin() * (2 * theta[None, :]).cos()
        w = u.new_tensor([-4, 1, 1, 1, 1]) * (n / (2 * math.pi)) ** 2
        op = mr.plan_stencil_steps(
            u,
            w,
            [(0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)],
            boundary=("periodic",) * 2,
            steps=1,
            representation="direct",
            parts=3,
        )
        errors.append(float((op(u) + 5 * u).norm() / u.norm()))
    assert all(3.9 < a / b < 4.1 for a, b in zip(errors, errors[1:], strict=False))


@pytest.mark.parametrize("r", [1, 2])
def test_masked_updates(r):
    case = (23, 21, r, 3)
    inputs = scene(case)
    x, *_, w, offsets = inputs
    expected = reference(case, inputs)
    direct = mr.stencil_steps(x, w, offsets, boundary=("periodic",) * 2, steps=2)
    for name in ("direct", "fft", "separable", "auto", "conv"):
        op, _ = make(case, inputs, name)
        torch.testing.assert_close(op(x), direct.x, rtol=3e-6, atol=2e-6)
        torch.testing.assert_close(
            reconstruct(inputs, op).cdouble(), expected, rtol=3e-6, atol=2e-6
        )
