"""Non-Cartesian encoding derivatives versus explicit Fourier matrices."""

import math

import mrlang as mr
import pytest
import torch
from test_encoding_solve import compare


def matrix(traj, shape):
    axes = [torch.arange(n, dtype=torch.float64) - n // 2 for n in shape]
    r = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flatten(0, -2)
    k = traj.flatten(0, -2).flip(-1) / torch.tensor(shape)
    return torch.exp(-2j * math.pi * (k @ r.T)) / math.sqrt(len(r))


def inputs():
    rng = torch.Generator().manual_seed(796)
    data = torch.randn(2, 3, 5, dtype=torch.complex64, generator=rng)
    maps = torch.randn(2, 3, 4, dtype=torch.complex64, generator=rng)
    k = torch.rand((3, 5, 2), generator=rng) * 2 - 1
    w = torch.randn(3, 1, generator=rng, dtype=torch.complex64)
    return data, maps, k, w


def test_joint():
    def fit(b, m, k, w):
        op = mr.Sense(
            m, traj=k, weights=w, toeplitz=False, tolerance=1e-6, upsampling=2
        )
        return mr.solve(
            mr.LeastSquares(op, b, 3), implicit=True, accuracy=3e-6, check=1
        ).x

    def ref(b, m, k, w):
        f = matrix(k, m.shape[1:]) * w.expand(b.shape[1:]).reshape(-1, 1)
        a = (f * m.flatten(1)[:, None, :]).flatten(0, 1)
        return torch.linalg.solve(
            a.mH @ a + 9 * torch.eye(12), a.mH @ b.flatten()
        ).reshape(3, 4)

    compare(fit, ref, inputs())


def test_fixed_points_learn_maps():
    data, maps, k, w = inputs()
    transform = mr.NUFFT(
        k, maps.shape, weights=w, toeplitz=False, tolerance=1e-6, upsampling=2
    )

    def fit(b, m):
        op = transform @ mr.Coils(m, m.shape[1:])
        return mr.solve(
            mr.LeastSquares(op, b, 3), implicit=True, accuracy=3e-6, check=1
        ).x

    def ref(b, m):
        f = matrix(k.double(), m.shape[1:]) * w.expand(b.shape[1:]).reshape(-1, 1)
        a = (f * m.flatten(1)[:, None, :]).flatten(0, 1)
        return torch.linalg.solve(
            a.mH @ a + 9 * torch.eye(12), a.mH @ b.flatten()
        ).reshape(3, 4)

    compare(fit, ref, [data, maps])


def test_points_only():
    data, _, k, _ = inputs()

    def fit(b, k):
        op = mr.NUFFT(k, (3, 4), toeplitz=False, tolerance=1e-6, upsampling=2)
        return mr.solve(
            mr.LeastSquares(op, b, 3), implicit=True, accuracy=3e-6, check=1
        ).x

    def ref(b, k):
        a = matrix(k, (3, 4))
        return torch.linalg.solve(
            a.mH @ a + 9 * torch.eye(12), a.mH @ b.flatten()
        ).reshape(3, 4)

    compare(fit, ref, [data[0], k])


def test_real_weight_refresh_and_version():
    data, maps, k, w = inputs()
    w = w.real.contiguous().requires_grad_()
    f = mr.NUFFT(k, maps.shape, weights=w, toeplitz=False, tolerance=1e-6, upsampling=2)
    a = f @ mr.Coils(maps, maps.shape[1:])
    problem = mr.LeastSquares(a, data, 3)
    x = mr.solve(problem, implicit=True).x
    with torch.no_grad():
        w.mul_(0.5)
    with pytest.raises(RuntimeError, match="modified"):
        x.real.sum().backward()
    y = mr.solve(problem, implicit=True).x
    fresh = mr.Sense(
        maps, traj=k, weights=w.detach(), toeplitz=False, tolerance=1e-6, upsampling=2
    )
    ref = mr.solve(mr.LeastSquares(fresh, data, 3), method="cg").x
    torch.testing.assert_close(y, ref)
    (gw,) = torch.autograd.grad(y.abs().square().sum(), w)
    assert gw.shape == w.shape and gw.norm() > 0


@pytest.mark.parametrize("change", ["trajectory", "replacement", "fixed"])
def test_inputs_must_match_during_backward(change):
    data, maps, k, w = inputs()
    k.requires_grad_(change != "fixed")
    op = mr.NUFFT(k, maps.shape, weights=w, toeplitz=False)
    a = op @ mr.Coils(maps.requires_grad_(), maps.shape[1:])
    x = mr.solve(mr.LeastSquares(a, data, 3), implicit=True).x
    with torch.no_grad():
        if change == "replacement":
            op.traj = op.traj.clone()
        else:
            k.mul_(0.75)
    with pytest.raises(RuntimeError, match="modified|replaced"):
        x.real.sum().backward()


def test_only_direct_pairs_and_image_budget():
    data, maps, k, w = inputs()
    k.requires_grad_()

    def task(toeplitz):
        a = mr.Sense(maps, traj=k, weights=w, toeplitz=toeplitz)
        return mr.LeastSquares(a, data, 3)

    with pytest.raises(ValueError, match="direct forward"):
        mr.solve(task("lines"), implicit=True)
    with pytest.raises(ValueError, match="fixed"):
        mr.solve(task(False))
    cap = 4 * maps[0].nbytes + data.nbytes
    with pytest.raises(MemoryError):
        mr.solve(task(False), implicit=True, memory=cap - 1)
    out = mr.solve(task(False), implicit=True, memory=cap)
    assert out.result.method == "cg" and out.peak_planned_bytes == cap
    assert torch.isfinite(torch.autograd.grad(out.x.real.sum(), k)[0]).all()


@pytest.mark.parametrize("adjoint", [False, True])
def test_sample_tangent_keeps_reverse_graph(adjoint):
    data, maps, k, _ = inputs()
    value = data[0] if adjoint else maps[0]

    def fit(x, k):
        op = mr.NUFFT(k, (3, 4), toeplitz=False, tolerance=1e-6, upsampling=2)
        return op.H(x) if adjoint else op(x)

    def ref(x, k):
        f = matrix(k, (3, 4))
        return (
            (f.mH @ x.flatten()).reshape(3, 4)
            if adjoint
            else (f @ x.flatten()).reshape(3, 5)
        )

    compare(fit, ref, [value, k])


def test_batched_trajectory_tangent_without_reverse_recording():
    _, maps, k, _ = inputs()
    batch = torch.stack((maps[0], maps[1]))
    direction = k.flip(0)
    ad = torch.autograd.forward_ad
    with torch.no_grad(), ad.dual_level():
        points = ad.make_dual(k, direction)
        op = mr.Sense(maps, traj=points, toeplitz=False, tolerance=1e-6, upsampling=2)
        dx = ad.unpack_dual(op(batch)).tangent
    eps = 2e-5

    def direct(step):
        f = matrix(k.double() + step * direction.double(), maps.shape[1:])
        return (batch[:, None].cdouble() * maps).flatten(2) @ f.T

    expected = (direct(eps) - direct(-eps)) / (2 * eps)
    torch.testing.assert_close(dx.flatten(2).cdouble(), expected, atol=1e-5, rtol=1e-4)
