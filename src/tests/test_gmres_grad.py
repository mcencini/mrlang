"""Converged GMRES on calibrated complex CPU systems, including higher orders."""

from functools import partial
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch

import mrlang as mr
import pytest
import torch
from mrlang import _gmres
from torch.autograd import forward_ad


def _calibration(n):
    # A full Cartesian acquisition with two coupled receiver channels
    # and a nonzero phase/gain per k-space sample.
    u = torch.arange(n) / n - 0.5
    i, j = torch.meshgrid(u, u, indexing="ij")
    w = torch.stack(
        (1.1 + 0.2j * i, 0.12 - 0.1j * j, 0.13j + 0.04 * i, 0.9 - 0.3j * j)
    ).reshape(2, 2, n, n)
    gain = (1 + 0.2 * i) * torch.exp(0.3j * j)
    shape = (2, n, n)
    f = mr.FFT(shape, (1, 2))
    op = f @ mr.Mix(w, shape) @ f.H @ mr.Diagonal(gain, shape)
    rng = torch.Generator().manual_seed(944)
    b, d, g = torch.randn((3, *shape), dtype=torch.complex64, generator=rng)
    return op, b, d, g, w, gain


def _reference(w, gain):
    # Independent dense DFT and block diagonal mixing in channel-major order.
    n = gain.size(0)
    axis = torch.arange(n, dtype=torch.float64) - n // 2
    f = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / n) / n**0.5
    fft = torch.kron(torch.eye(2), torch.kron(f, f))
    mix = torch.cat(
        [torch.cat([t.flatten().diag() for t in row], 1) for row in w]
    ).cdouble()
    return fft @ mix @ fft.mH @ gain.flatten().repeat(2).diag().cdouble()


def _direct(b, w, gain):
    def transform(x, inverse):
        fft = torch.fft.ifft2 if inverse else torch.fft.fft2
        axes = (-2, -1)
        return torch.fft.fftshift(
            fft(torch.fft.ifftshift(x, dim=axes), norm="ortho"), dim=axes
        )

    rhs = transform(b.cdouble(), True).movedim(0, -1).unsqueeze(-1)
    image = torch.linalg.solve(w.permute(2, 3, 0, 1).cdouble(), rhs)
    return transform(image.squeeze(-1).movedim(-1, 0), False) / gain


def _solve(a, b, **kw):
    return mr.gmres(a, b, restart=5, iters=60, tol=2e-6, implicit=True, **kw)


def _value(a, b):
    return _solve(a, b).x


def _jvp(solve, b, d):
    with torch.no_grad(), forward_ad.dual_level():
        x = solve(forward_ad.make_dual(b, d))
        return forward_ad.unpack_dual(x).tangent


def _vjp(solve, b, g):
    v = b.detach().requires_grad_()
    return torch.autograd.grad(solve(v), v, g)[0]


def _hvp(solve, b, d):
    v = b.detach().requires_grad_()
    energy = solve(v).abs().square().sum()
    grad = torch.autograd.grad(energy, v, create_graph=True)[0]
    return torch.autograd.grad(grad, v, d)[0]


@pytest.mark.parametrize("fallback", [False, True])
def test_calibrated_system(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(_gmres, "solver_library", lambda kind: None)
    a, b, d, g, w, gain = _calibration(4)
    h = _reference(w, gain)
    assert (h - h.mH).norm() > 0.1
    solve = partial(_value, a)
    x = solve(b)
    tangent = _jvp(solve, b, d)
    adjoint = _vjp(solve, b, g)
    hessian = _hvp(solve, b, d)
    torch.testing.assert_close(
        _direct(b, w, gain).flatten(), torch.linalg.solve(h, b.flatten().cdouble())
    )
    dx = torch.linalg.solve(h, d.flatten().cdouble())
    for y, ref in (
        (x, torch.linalg.solve(h, b.flatten().cdouble())),
        (tangent, dx),
        (adjoint, torch.linalg.solve(h.mH, g.flatten().cdouble())),
        (hessian, 2 * torch.linalg.solve(h.mH, dx)),
    ):
        assert (y.flatten().cdouble() - ref).norm() < 1e-5 * ref.norm()
    torch.testing.assert_close(
        torch.vdot(g.flatten(), tangent.flatten()),
        torch.vdot(adjoint.flatten(), d.flatten()),
        rtol=2e-5,
        atol=2e-5,
    )
    for step in (0.25, 0.125, 0.0625):
        diff = (_solve(a, b + step * d).x - _solve(a, b - step * d).x) / (2 * step)
        assert (diff - tangent).norm() < 1e-4 * tangent.norm()


def test_nonconvergence_checked_in_every_direction():
    a = mr.Diagonal(torch.tensor([1.0, 2.0, 3.0]))
    b = torch.ones(3, dtype=torch.complex64)
    opts = dict(restart=1, iters=1, tol=1e-6)
    assert not mr.gmres(a, b, **opts).converged
    opts["implicit"] = True
    with pytest.raises(RuntimeError, match="did not converge"):
        mr.gmres(a, b, **opts)
    x = torch.zeros_like(b, requires_grad=True)
    y = mr.gmres(a, x, **opts).x
    with pytest.raises(RuntimeError, match="did not converge"):
        torch.autograd.grad(y, x, b)
    with forward_ad.dual_level(), pytest.raises(RuntimeError, match="did not converge"):
        mr.gmres(a, forward_ad.make_dual(x, b), **opts)


@pytest.mark.parametrize("replace", [False, True])
def test_fixed_sources_through_backward(replace):
    w = torch.tensor([1.0, 2.0, 3.0])
    a = mr.Diagonal(w)
    b = torch.ones(3, dtype=torch.complex64, requires_grad=True)
    x = _solve(a, b).x
    if replace:
        a.weights = w.clone()
    else:
        w.add_(1)
    with pytest.raises(RuntimeError, match="modified|tensor replaced"):
        torch.autograd.grad(x, b, b)


def test_refuse_unsupported_and_singular_factors():
    b = torch.zeros(2, dtype=torch.complex64)
    mask = mr.Sampling(torch.tensor([1.0, 0.0]))
    # A zero-load success gives no evidence that the map is invertible.
    assert mr.gmres(mask, b, restart=2, iters=4).converged
    w = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    tall = mr.Mix(torch.ones((3, 2)), b.shape)
    for a in (
        mask,
        mr.Diagonal(torch.tensor([float("inf"), 1.0])),
        mr.Mix(w, b.shape),
        mr.Mix(torch.diag(torch.tensor([1.0, 1e-9])), b.shape),
        mr.Mix(w * torch.nan, b.shape),
        mr.Mix(w.clone().requires_grad_(), b.shape),
        mr.Mix(torch.ones((2, 3)), (3,)) @ tall,
    ):
        with pytest.raises(ValueError):
            _solve(a, b)
    with pytest.raises(TypeError, match="implicit"):
        mr.gmres(mask, b, restart=2, iters=4, implicit=1)


def test_rank_setup_and_replay_budgets(monkeypatch):
    # One square channel matrix is larger than the solver's vector state.
    n = 24
    b = torch.ones(n, dtype=torch.complex64, requires_grad=True)
    a = mr.Mix(torch.eye(n), b.shape)
    r = _solve(a, b)
    plain = mr.gmres(a, b.detach(), restart=5, iters=60)
    assert r.state_bytes > plain.state_bytes
    cap = r.state_bytes
    y = _solve(a, b, max_state_bytes=cap).x
    torch.testing.assert_close(torch.autograd.grad(y, b, b, retain_graph=True)[0], b)
    monkeypatch.setattr(
        torch.linalg, "svdvals", lambda *args: pytest.fail("rank setup")
    )
    with pytest.raises(MemoryError):
        _solve(a, b, max_state_bytes=cap - 1)
    with mr.memory(budget=cap - 1), pytest.raises(MemoryError):
        torch.autograd.grad(y, b, b)


def test_backward_saves_only_fixed_inputs():
    a, b, _, g, w, gain = _calibration(4)
    retained = []

    def pack(t):
        retained.append(t.data_ptr())
        return t

    b = b.detach().requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        x = _solve(a, b).x
    assert sorted(retained) == sorted([w.data_ptr(), gain.data_ptr()])
    torch.autograd.grad(x, b, g)


def test_rank_check_tiles_all_sites_and_preserves_broadcast(monkeypatch):
    sizes = []
    svdvals = torch.linalg.svdvals

    def track(blocks):
        sizes.append(len(blocks))
        return svdvals(blocks)

    monkeypatch.setattr(torch.linalg, "svdvals", track)
    shape = (2, 2048)
    b = torch.zeros(shape, dtype=torch.complex64)
    shared = torch.eye(2)[:, :, None].expand(2, *shape)
    _solve(mr.Mix(shared, shape), b)
    assert sizes == [1]
    sizes.clear()
    local = shared.clone()
    local[1, 1, -1] = 0
    with pytest.raises(ValueError, match="full-rank"):
        _solve(mr.Mix(local, shape), b)
    assert sum(sizes) == 2048 and max(sizes) <= 1024


if __name__ == "__main__":

    if not hasattr(_gmres.solver_library("cpu"), "mrlang_cpu_gmres"):
        raise RuntimeError("rebuild CPU solvers to time native GMRES")

    def measure(name, f, *args):
        products = []
        run = _gmres._run

        def count(*args):
            r = run(*args)
            products.append(
                (r.forward_calls, r.state_bytes, r.residual / r.initial_residual)
            )
            return r

        with patch.object(_gmres, "_run", count):
            y = f(*args)
        times, cpu = [], []
        for _ in range(7):
            start, used = perf_counter(), process_time()
            f(*args)
            times.append(1000 * (perf_counter() - start))
            cpu.append(1000 * (process_time() - used))
        print(
            name,
            round(median(times), 3),
            "ms wall",
            round(median(cpu), 3),
            "ms CPU",
            products,
            flush=True,
        )

        return y

    for n in (8, 32):
        a, b, d, g, w, gain = _calibration(n)
        direct = partial(_direct, w=w, gain=gain)
        solve = partial(_value, a)
        print(n)
        for method, arg in ((None, None), (_jvp, d), (_vjp, g), (_hvp, d)):
            if method is None:
                ref = measure("direct", direct, b)
                actual = measure("GMRES", solve, b)
            else:
                ref = measure("direct" + method.__name__, method, direct, b, arg)
                actual = measure("GMRES" + method.__name__, method, solve, b, arg)
            error = float((actual - ref).norm() / ref.norm())
            assert error < 1e-5
            print("relative error", error)
