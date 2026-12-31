"""Converged GMRES with jointly varying data and encoding parameters."""

import mrlang as mr
import pytest
import torch
from mrlang import _gmres
from test_encoding_solve import compare
from test_gmres_grad import _calibration, _reference, _solve


def _fit(b, matrix, gain):
    f = mr.FFT(b.shape, axes=(1, 2))
    op = f @ mr.Mix(matrix, b.shape) @ f.H @ mr.Diagonal(gain, b.shape)
    return _solve(op, b).x


def _dense(b, matrix, gain):
    return torch.linalg.solve(_reference(matrix, gain), b.flatten()).reshape_as(b)


@pytest.mark.parametrize("fallback", [False, True])
def test_trainable_mix_gains_data(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(_gmres, "solver_library", lambda kind: None)
    _, b, _, _, matrix, gain = _calibration(4)
    compare(_fit, _dense, (b, matrix, gain))


@pytest.mark.parametrize("real", [False, True])
def test_gains_with_fixed_mix(real):
    _, b, _, _, matrix, gain = _calibration(4)
    if real:
        gain = gain.abs()
    compare(
        lambda b, v: _fit(b, matrix, v), lambda b, v: _dense(b, matrix, v), (b, gain)
    )


def test_repeated_adjoint_gain():
    b = torch.tensor([1 + 0.1j, -0.4 + 0.3j, 0.7j], dtype=torch.complex64)
    gain = torch.tensor([1 - 0.2j, 0.9 + 0.2j, 1.1 - 0.1j], dtype=b.dtype)

    def fit(b, w):
        d = mr.Diagonal(w)
        return _solve(d.H @ d, b).x

    compare(fit, lambda b, w: b / (w.conj() * w), (b, gain))


def test_adjoint_mix_gain():
    b = torch.tensor([1 + 0.1j, -0.4 + 0.3j, 0.7j], dtype=torch.complex64)
    gain = torch.tensor([1 - 0.2j, 0.9 + 0.2j, 1.1 - 0.1j], dtype=b.dtype)
    matrix = torch.eye(3, dtype=b.dtype)
    matrix[1, 2] = 0.1j

    def fit(b, m, w):
        a = mr.Diagonal(w) @ mr.Mix(m, b.shape)
        return _solve(a.H, b).x

    compare(
        fit, lambda b, m, w: torch.linalg.solve((w.diag() @ m).mH, b), (b, matrix, gain)
    )


def test_parameter_only_forward_and_nonconvergence():
    from torch.autograd import forward_ad

    b = torch.tensor([1, 0], dtype=torch.complex64)
    w = torch.diag(torch.tensor([1.0, 2.0]))
    dw = torch.ones_like(w)
    opts = dict(restart=1, iters=1, tol=1e-6, implicit=True)
    with forward_ad.dual_level():
        a = mr.Mix(forward_ad.make_dual(w, dw), b.shape)
        _, dx = forward_ad.unpack_dual(_solve(a, b).x)
        torch.testing.assert_close(dx, torch.tensor([-1.0, -0.5], dtype=b.dtype))
        with pytest.raises(RuntimeError, match="did not converge"):
            mr.gmres(a, b, **opts)
    w.requires_grad_()
    a = mr.Mix(w, b.shape)
    with pytest.raises(RuntimeError, match="did not converge"):
        mr.gmres(a, torch.ones_like(b), **opts)
    x = mr.gmres(a, b, **opts).x
    with pytest.raises(RuntimeError, match="did not converge"):
        torch.autograd.grad(x, w, torch.ones_like(b))


def test_trainable_guards():
    b = torch.ones(2, dtype=torch.complex64)
    w = torch.ones(2, requires_grad=True)
    opts = dict(restart=2, iters=5)
    with pytest.raises(ValueError, match="fixed"):
        mr.gmres(mr.Diagonal(w), b, **opts)
    for a in (
        mr.Sampling(w),
        mr.Diagonal(w * 0),
        mr.Diagonal(w, storage=torch.bfloat16),
        mr.Mix(torch.ones((2, 2), requires_grad=True), b.shape),
        mr.Mix(torch.ones((2, 3)), (3,))
        @ mr.Mix(torch.ones((3, 2), requires_grad=True), b.shape),
    ):
        with pytest.raises(ValueError):
            mr.gmres(a, b, implicit=True, **opts)


@pytest.mark.parametrize("replace", [False, True])
def test_gain_change_invalidates_backward(replace):
    gain = torch.ones(2, requires_grad=True)
    op = mr.Diagonal(gain)
    b = torch.ones(2, dtype=torch.complex64)
    x = _solve(op, b).x
    if replace:
        op.weights = gain.detach().clone()
    else:
        with torch.no_grad():
            gain.add_(0.25)
    with pytest.raises(RuntimeError, match="modified|tensor replaced"):
        torch.autograd.grad(x, gain, b)


def test_refresh_broadcast_gain_and_share_state_limit():
    gain = torch.ones(2, 1, requires_grad=True)
    b = torch.ones(2, 3, dtype=torch.complex64)
    op = mr.Diagonal(gain, b.shape)
    state = _solve(op, b).state_bytes
    with torch.no_grad():
        gain[1].mul_(2)
    with pytest.raises(MemoryError):
        _solve(op, b, max_state_bytes=state - 1)
    x = _solve(op, b, max_state_bytes=state).x
    torch.testing.assert_close(x, b / gain)
    g = torch.autograd.grad(x, gain, b, retain_graph=True)[0]
    torch.testing.assert_close(g, -3 / gain.square())
    with mr.memory(budget=state - 1), pytest.raises(MemoryError):
        torch.autograd.grad(x, gain, b)


def test_retains_solution_and_sources_without_basis():
    _, b, _, _, w, gain = _calibration(4)
    w.requires_grad_()
    gain.requires_grad_()
    f = mr.FFT(b.shape, axes=(1, 2))
    op = f @ mr.Mix(w, b.shape) @ f.H @ mr.Diagonal(gain, b.shape)
    retained = []

    def pack(t):
        retained.append(t.data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        x = _solve(op, b).x
    assert sorted(retained) == sorted(t.data_ptr() for t in (x, w, gain))
    torch.autograd.grad(x, (w, gain), b)


if __name__ == "__main__":
    from statistics import median
    from time import perf_counter, process_time
    from unittest.mock import patch

    from test_encoding_solve import squared_norm
    from test_gmres_grad import _direct

    def joint(solve, args, direction):
        energy = squared_norm(solve(*args))
        grad = torch.autograd.grad(energy, args, create_graph=True)
        return torch.autograd.grad(grad, args, direction)

    def bench(solve, args, direction):
        wall, cpu = [], []
        for _ in range(7):
            start, used = perf_counter(), process_time()
            joint(solve, args, direction)
            wall.append(1000 * (perf_counter() - start))
            cpu.append(1000 * (process_time() - used))
        print(solve.__name__, median(wall), "ms wall", median(cpu), "ms CPU")

    def experiment(n):
        _, b, _, _, w, gain = _calibration(n)
        args = tuple(v.requires_grad_() for v in (b, w, gain))
        gen = torch.Generator().manual_seed(947)
        direction = tuple(
            torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args
        )
        calls = []
        run = _gmres._run

        def count(*args):
            r = run(*args)
            calls.append(
                (r.forward_calls, r.state_bytes, r.residual / r.initial_residual)
            )
            return r

        with patch.object(_gmres, "_run", count):
            actual = joint(_fit, args, direction)
        ref = joint(_direct, args, direction)
        errors = [
            float((x - r).norm() / r.norm()) for x, r in zip(actual, ref, strict=True)
        ]
        assert max(errors) < 1e-5
        print(n, calls, errors)
        bench(_fit, args, direction)
        bench(_direct, args, direction)

    if not hasattr(_gmres.solver_library("cpu"), "mrlang_cpu_gmres"):
        raise RuntimeError("rebuild CPU solvers to time native GMRES")
    for n in (8, 32):
        experiment(n)
