"""Accuracy on the original system, including after rejected corrections."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _adaptive_cg as adaptive
from mrlang import _runtime


def problem(h=4, w=6, damp=0.5, scale=1.0, weak=False):
    rng = torch.Generator().manual_seed(837)
    maps = torch.randn(4, h, w, generator=rng, dtype=torch.complex64)
    maps /= maps.norm(dim=0)
    if weak:
        maps *= torch.logspace(-3, 0, h * w).reshape(h, w)
    mask = torch.rand(h, w, generator=rng) < 0.6
    data = scale * torch.randn(maps.shape, generator=rng, dtype=maps.dtype)
    p = mr.LeastSquares(mr.Sense(maps, mask=mask), data, damp)

    # Independent dense DFT with both spatial and frequency origins shifted.
    def dft(n):
        positions = torch.arange(n, dtype=torch.float64) - n // 2
        return torch.exp(
            (-2j * math.pi / n) * torch.outer(positions, positions)
        ) / math.sqrt(n)

    f = torch.kron(dft(h), dft(w))
    e = (mask.reshape(1, -1, 1) * f * maps.cdouble().reshape(4, 1, -1)).reshape(
        -1, h * w
    )
    matrix = e.mH @ e + damp**2 * torch.eye(h * w, dtype=torch.complex128)
    return p, matrix, e.mH @ data.cdouble().flatten()


def check(result, matrix, rhs, accuracy):
    x = result.x.flatten()
    exact = torch.linalg.solve(matrix, rhs)
    ratio = float((matrix @ x - rhs).norm() / rhs.norm())
    assert x.dtype == torch.complex128
    assert result.corrections[-1].outcome == "verified"
    assert result.relative_residual <= accuracy
    assert ratio == pytest.approx(result.relative_residual, abs=2e-14)
    assert (x - exact).norm() / exact.norm() <= result.image_bound + 1e-10


def native():
    if _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None:
        pytest.skip("needs generated CPU passes and native CG")


@pytest.mark.parametrize("scale", [1e-35, 1.0, 1e35])
@pytest.mark.parametrize("accuracy", [0.02, 1e-6, 1e-11])
def test_original_accuracy_and_scaling(accuracy, scale):
    p, h, b = problem(5, 7, scale=scale)
    result = mr.adaptive_cg(p, accuracy=accuracy)
    check(result, h, b, accuracy)


def test_native_stages_and_original_weights():
    native()
    p, h, b = problem()
    before = p.data.clone()
    out = mr.adaptive_cg(p, accuracy=0.02, map_policy="compact")
    check(out, h, b, 0.02)
    first = out.corrections[0]
    assert first.map_storage == torch.bfloat16 and first.operator_error > 0
    assert first.arithmetic == torch.float32 and first.retained_bytes > 0
    strict = mr.adaptive_cg(p, accuracy=1e-11)
    check(strict, h, b, 1e-11)
    assert strict.corrections[0].operator_error == 0
    assert strict.corrections[0].map_storage == torch.complex64
    assert len(strict.corrections) >= 2
    assert torch.equal(before, p.data)


@pytest.mark.parametrize("bad,outcome", [(0.0, "stagnation"), (math.inf, "nonfinite")])
def test_discard_bad_updates_and_promote(monkeypatch, bad, outcome):
    native()
    p, h, b = problem()
    cg = adaptive.cg

    def poison(normal, rhs, **kwargs):
        if rhs.dtype == torch.complex64:
            return torch.full_like(rhs, bad)
        return cg(normal, rhs, **kwargs)

    monkeypatch.setattr(adaptive, "cg", poison)
    out = mr.adaptive_cg(p, accuracy=0.02, map_policy="compact")
    check(out, h, b, 0.02)
    low, full, double = out.corrections
    assert low.operator_error > 0 and full.operator_error == 0
    assert low.outcome == full.outcome == outcome
    assert double.arithmetic == torch.float64


def test_image_target_and_condition_screen():
    p, h, b = problem(damp=0.005, weak=True)
    strict = mr.adaptive_cg(p, accuracy=0.01, image_accuracy=0.01)
    check(strict, h, b, 0.01)
    assert strict.image_bound <= 0.01
    p, h, b = problem(damp=1e-5)
    result = mr.adaptive_cg(p, accuracy=1e-10)
    check(result, h, b, 1e-10)
    assert "condition" in result.decisions[0]
    assert result.corrections[0].arithmetic == torch.float64


def test_double_fallback_with_no_generated_library(monkeypatch):
    p, h, b = problem()
    monkeypatch.setattr(_runtime, "cpu_lines", lambda: None)
    out = mr.adaptive_cg(p, accuracy=1e-10)
    check(out, h, b, 1e-10)
    assert len(out.corrections) == 1 and "unavailable" in out.decisions[0]


def test_zero_rhs_and_refused_inputs():
    p, _, _ = problem()
    zero = mr.adaptive_cg(mr.LeastSquares(p.encoding, torch.zeros_like(p.data), 0.5))
    assert not zero.x.any() and not zero.corrections and zero.image_bound == 0
    with pytest.raises(FloatingPointError, match="original target"):
        mr.adaptive_cg(p, accuracy=1e-12, iters=1)
    for target in [0, 1, True, float("nan")]:
        with pytest.raises(ValueError, match="image_accuracy"):
            mr.adaptive_cg(p, image_accuracy=target)
    with pytest.raises(ValueError, match="positive damping"):
        mr.adaptive_cg(mr.LeastSquares(p.encoding, p.data, 0))
    with pytest.raises(ValueError, match="fixed"):
        mr.adaptive_cg(mr.LeastSquares(p.encoding, p.data.requires_grad_(), 0.5))


def test_small_normal_residual_can_hide_a_bad_image():
    native()
    maps = torch.zeros(2, 4, 4, dtype=torch.complex64)
    maps[0].fill_(1)
    maps[0, 0, 0] = 0.01
    a = mr.FFT(maps.shape, axes=(1, 2)) @ mr.Coils(maps, (4, 4))
    axes = (-2, -1)
    data = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(maps, dim=axes), norm="ortho"), dim=axes
    )
    p = mr.LeastSquares(a, data, 0.01)
    y = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(data.cdouble(), dim=axes), norm="ortho"),
        dim=axes,
    )
    exact = (maps.conj() * y).sum(0) / (
        maps.cdouble().abs().square().sum(0) + p.damp**2
    )
    loose = mr.adaptive_cg(p, accuracy=0.01)
    guarded = mr.adaptive_cg(p, accuracy=0.01, image_accuracy=0.01)
    assert loose.relative_residual <= 0.01 and guarded.relative_residual <= 0.01
    assert (loose.x - exact).norm() / exact.norm() > 0.1
    assert (guarded.x - exact).norm() / exact.norm() <= guarded.image_bound + 1e-10
    assert guarded.image_bound <= 0.01


def test_strict_screen_skips_bf16_trial(monkeypatch):
    native()
    p, _, _ = problem()
    planner = adaptive.plan_precision
    seen = []

    def record(op, **kwargs):
        seen.append(op._factors()[-1]._asked)
        return planner(op, **kwargs)

    monkeypatch.setattr(adaptive, "plan_precision", record)
    mr.adaptive_cg(p, accuracy=1e-10)
    assert seen == [True]
