"""Structural choice for pointwise and Fourier-diagonal imaging problems."""

import mrlang as mr
import pytest
import torch
from test_encoding_solve import compare
from test_problem_grad import check_derivatives


def inputs():
    rng = torch.Generator().manual_seed(259)
    m, b = (
        torch.randn((3, 4, 5), dtype=torch.complex64, generator=rng) for _ in range(2)
    )
    # Equal power along both axes, with phase varying within each coil.
    w = torch.tensor([1, 1j, -1, -1j, 1], dtype=torch.complex64).expand_as(m).clone()
    return m, b, w


def matrix(m, w):
    n = m[0].numel()
    eye = torch.eye(n, dtype=torch.complex128)
    basis = eye.view(n, 1, *m.shape[1:]) * m
    axes = (-2, -1)
    y = torch.fft.fftn(torch.fft.ifftshift(basis, dim=axes), dim=axes, norm="ortho")
    return (w * torch.fft.fftshift(y, dim=axes)).flatten(1).T


def weighted(m, w):
    return (
        mr.Diagonal(w)
        @ mr.FFT(m.shape, (1, 2), centred=True)
        @ mr.Coils(m, m.shape[1:])
    )


def test_trainable_phase_and_maps():
    m, b, w = inputs()

    def fit(b, m, w):
        task = mr.LeastSquares(weighted(m, w), b, 2)
        out = mr.solve(task, implicit=True, memory=4 * m[0].nbytes + b.nbytes)
        assert out.result.method == "direct" and "pointwise" in out.result.reason
        assert out.adjoint_tile == 0 and out.precision is None
        return out.x

    def ref(b, m, w):
        # The perturbations break constant power. The derivative still
        # has to include the full encoding on both sides of the normal.
        a = matrix(m, w)
        return torch.linalg.solve(
            a.mH @ a + 4 * torch.eye(a.size(1)), a.mH @ b.flatten()
        ).reshape(m.shape[1:])

    compare(fit, ref, [b, m, w])


def test_data_adjoint_and_budget():
    m, b, w = inputs()
    op = weighted(m, w)
    cap = 4 * b.nbytes + b[0].nbytes
    out = check_derivatives(op, b, matrix(m, w), 1, memory=cap)
    assert out.result.method == "direct" and out.peak_planned_bytes == cap
    assert out.tile == out.peak_gram_bytes == 0
    task = mr.LeastSquares(op, b, 1)
    with pytest.raises(MemoryError, match="pointwise"):
        mr.solve(task, implicit=True, method="direct", memory=cap - 1)
    low = mr.solve(task, implicit=True, memory=cap - 1)
    assert low.result.method == "cg" and "pointwise" in low.refusals[0]


@pytest.mark.parametrize("kind", ["coils", "full", "fourier", "diagonal"])
def test_direct_and_pins(kind):
    m, b, w = inputs()
    if kind == "coils":
        a = mr.Coils(m, m.shape[1:])
    elif kind == "full":
        a = mr.Sense(m)
    else:
        a = mr.Diagonal(m[0])
        b = b[0]
        if kind == "fourier":
            a = a @ mr.FFT(b.shape, (0, 1))
    task = mr.LeastSquares(a, b, 1)
    out = mr.solve(task)
    assert out.result.method == "direct" and out.result.iterations == 0
    assert out.precision is None and not out.refusals
    assert out.result.normal_residual <= 1e-5 * out.result.initial_normal_residual
    cap = out.peak_planned_bytes
    torch.testing.assert_close(out.x, mr.solve(task, method="direct", memory=cap).x)
    with pytest.raises(MemoryError):
        mr.solve(task, method="direct", memory=cap - 1)
    with pytest.raises(ValueError, match="precision"):
        mr.solve(task, precision="double")
    for args in [dict(optimize="memory"), dict(method="cg")]:
        cg = mr.solve(task, check=1, **args)
        assert cg.result.method == "cg"
        torch.testing.assert_close(out.x, cg.x, atol=2e-5, rtol=3e-5)


def test_recheck_power():
    m, b, w = inputs()
    task = mr.LeastSquares(weighted(m, w), b, 1)
    assert mr.solve(task).result.method == "direct"
    w[0, 0, 0] = 2
    assert mr.solve(task).result.method != "direct"


def test_failed_residual_falls_back_only_for_auto(monkeypatch):
    from mrlang import _diagonal

    m, b, _ = inputs()
    task = mr.LeastSquares(mr.Coils(m, m.shape[1:]), b, 1)
    monkeypatch.setattr(_diagonal, "shifted", lambda a, b, **kw: torch.zeros_like(b))
    with pytest.raises(FloatingPointError, match="residual"):
        mr.solve(task, method="direct")
    out = mr.solve(task)
    assert out.result.method == "cg" and "residual" in out.refusals[0]
