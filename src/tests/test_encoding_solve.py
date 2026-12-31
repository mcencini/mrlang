"""Trainable fixed-shape acquisition solves against dense complex128 systems."""

import mrlang as mr
import pytest
import torch
from test_least_squares import problem as dense_problem
from test_least_squares_aliases import weighted_grid
from torch.autograd import forward_ad


def squared_norm(x):
    # abs has a singular derivative at zero. Squaring real and imaginary
    # components directly preserves the Hessian at a zero reconstruction.
    return torch.view_as_real(x.resolve_conj()).square().sum()


def products(solve, args, tangents):
    x = solve(*args)
    loss = squared_norm(x)
    grad = torch.autograd.grad(loss, args, create_graph=True)
    hv = torch.autograd.grad(grad, args, tangents)
    with forward_ad.dual_level():
        dual = [forward_ad.make_dual(x, v) for x, v in zip(args, tangents, strict=True)]
        y = solve(*dual)
        dx = forward_ad.unpack_dual(y).tangent
        g = torch.autograd.grad(squared_norm(y), args)
        mixed = [forward_ad.unpack_dual(z).tangent for z in g]
    with forward_ad.dual_level():
        dual = [forward_ad.make_dual(x, v) for x, v in zip(args, tangents, strict=True)]
        loss_dot = forward_ad.unpack_dual(squared_norm(solve(*dual))).tangent
        other = torch.autograd.grad(loss_dot, args)
    return (x, dx, *grad, *hv, *mixed, *other)


def compare(fit, reference, args):
    rng = torch.Generator().manual_seed(791)
    args = [v.requires_grad_() for v in args]
    directions = [torch.randn(v.shape, dtype=v.dtype, generator=rng) for v in args]

    # Differentiate the dense solution once. Use independent centered
    # differences of its gradient for all three Hessian products.
    def dense(step):
        params = [
            (
                v.detach().to(torch.complex128 if v.is_complex() else torch.float64)
                + step * d.to(torch.complex128 if v.is_complex() else torch.float64)
            ).requires_grad_()
            for v, d in zip(args, directions, strict=True)
        ]
        x = reference(*params)
        return x, torch.autograd.grad(squared_norm(x), params)

    x, grad = dense(0)
    eps = 2e-5
    plus, gp = dense(eps)
    minus, gm = dense(-eps)
    dx = (plus - minus) / (2 * eps)
    hv = tuple((p - m) / (2 * eps) for p, m in zip(gp, gm, strict=True))
    expected = (x, dx, *grad, *hv, *hv, *hv)
    for result, ref in zip(products(fit, args, directions), expected, strict=True):
        torch.testing.assert_close(result.to(ref), ref, atol=1e-5, rtol=1e-4)
    with torch.no_grad(), forward_ad.dual_level():
        dual = [
            forward_ad.make_dual(x, v) for x, v in zip(args, directions, strict=True)
        ]
        dx = forward_ad.unpack_dual(fit(*dual)).tangent
        torch.testing.assert_close(
            dx.to(expected[1]), expected[1], atol=1e-5, rtol=1e-4
        )


@pytest.mark.parametrize("kind", ["real", "complex"])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("method", ["auto", "cg"])
def test_trainable_sense(kind, inverse, method):
    _, data, maps, weights = weighted_grid(kind, inverse=inverse)
    shape = maps.shape[1:]
    eye = torch.eye(maps[0].numel(), dtype=torch.complex128)
    axes = (-2, -1)
    fft = torch.fft.ifftn if inverse else torch.fft.fftn

    def ref(b, m, w):
        basis = eye.view(len(eye), 1, *shape) * m
        y = fft(torch.fft.ifftshift(basis, dim=axes), dim=axes, norm="ortho")
        matrix = (w * torch.fft.fftshift(y, dim=axes)).flatten(1).T
        x = torch.linalg.solve(
            matrix.mH @ matrix + 16 * eye, matrix.mH @ b.cdouble().flatten()
        )
        return x.reshape(shape)

    def fit(b, m, w):
        op = (
            mr.Diagonal(w)
            @ mr.FFT(m.shape, (1, 2), inverse=inverse)
            @ mr.Coils(m, shape)
        )
        out = mr.solve(
            mr.LeastSquares(op, b, 4),
            implicit=True,
            method=method,
            memory="16KiB",
            accuracy=3e-6,
            check=1,
        )
        if method == "auto":
            assert out.result.method == "direct" and 0 < out.adjoint_tile < 9
        else:
            assert out.result.method == "cg"
        return out.x

    compare(fit, ref, [data, maps, weights])


@pytest.mark.parametrize("adjoint", [False, True])
def test_dense_matrix(adjoint):
    matrix, _, b = dense_problem(5, 4)

    def ref(b, m):
        a = m.cdouble()
        return torch.linalg.solve(
            a.mH @ a + torch.eye(4, dtype=a.dtype), a.mH @ b.cdouble()
        )

    def fit(b, m):
        op = mr.Mix(m.mH, (5,)).H if adjoint else mr.Mix(m, (4,))
        out = mr.solve(mr.LeastSquares(op, b, 1), implicit=True, memory=168, check=1)
        assert out.result.method == "cg" and out.peak_planned_bytes == 168
        return out.x

    compare(fit, ref, [b, matrix])


def test_broadcast_sampling_refresh_and_mutation():
    _, data, maps, _ = weighted_grid("real")
    line = torch.ones(1, 9, requires_grad=True)
    mask = mr.Sampling(line, maps.shape)
    op = mask @ mr.FFT(maps.shape, (1, 2)) @ mr.Coils(maps, maps.shape[1:])
    problem = mr.LeastSquares(op, data, 3)
    x = mr.solve(problem, implicit=True).x
    with torch.no_grad():
        line[:, 1::3] = 0.25
    with pytest.raises(RuntimeError, match="modified"):
        x.real.sum().backward()
    new = mr.solve(problem, implicit=True).x
    fresh = (
        mr.Sampling(line.detach().clone(), maps.shape)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps, maps.shape[1:])
    )
    ref = mr.solve(mr.LeastSquares(fresh, data, 3)).x
    torch.testing.assert_close(new, ref, rtol=5e-5, atol=2e-6)
    mask.weights = mask.weights.clone()
    with pytest.raises(RuntimeError, match="replaced"):
        new.real.sum().backward()


def test_shared_and_broadcast_weights():
    w = torch.tensor([1.0, 2.0, 3.0])
    b = torch.arange(6).reshape(2, 3).cfloat() + 1j

    def fit(b, w):
        op = mr.Diagonal(w, b.shape) @ mr.FFT(b.shape, 1) @ mr.Diagonal(w, b.shape)
        return mr.solve(mr.LeastSquares(op, b, 2), implicit=True, check=1).x

    def ref(b, w):
        f = torch.fft.fftshift(
            torch.fft.fft(
                torch.fft.ifftshift(torch.eye(3, dtype=b.dtype), dim=1), norm="ortho"
            ),
            dim=1,
        )
        a = w[:, None] * f.T * w
        j = torch.linalg.solve(a.mH @ a + 4 * torch.eye(3), a.mH)
        return b @ j.T

    compare(fit, ref, [b, w])


def test_sensitivity_budget_and_residual():
    m, _, b = dense_problem(5, 4)
    task = mr.LeastSquares(mr.Mix(m.requires_grad_(), (4,)), torch.zeros_like(b), 1)
    with pytest.raises(MemoryError):
        mr.solve(task, implicit=True, memory=167)
    x = mr.solve(task, implicit=True, iters=1, memory=168).x
    with mr.memory(budget=167), pytest.raises(MemoryError, match="sensitivity"):
        x.real.sum().backward(retain_graph=True)
    with pytest.raises(FloatingPointError, match="sensitivity"):
        x.real.sum().backward()
    with pytest.raises(ValueError, match="fixed"):
        mr.solve(task)
    for pin in ("lsqr", "lsmr"):
        with pytest.raises(ValueError, match="trainable"):
            mr.solve(task, implicit=True, method=pin)


def test_trainable_budget_switches_before_primal():
    _, b, maps, w = weighted_grid("complex")
    a = (
        mr.Diagonal(w)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps.requires_grad_(), maps.shape[1:])
    )
    task = mr.LeastSquares(a, b, 4)
    cap = 4 * maps[0].nbytes + b.nbytes
    out = mr.solve(task, implicit=True, memory=cap)
    assert out.result.method == "cg" and out.peak_planned_bytes == cap
    assert "adjoint" in out.refusals[0]
    with pytest.raises(MemoryError, match="adjoint"):
        mr.solve(task, implicit=True, method="direct", memory=cap)
    g = torch.autograd.grad(out.x.abs().square().sum(), maps)[0]
    ref = mr.solve(task, implicit=True, method="direct")
    want = torch.autograd.grad(ref.x.abs().square().sum(), maps)[0]
    torch.testing.assert_close(g, want, rtol=1e-4, atol=1e-5)


def test_simplified_coil_normal_keeps_both_occurrences():
    maps = torch.tensor([[1.0, -0.1], [0.2, 0.3]], requires_grad=True)
    b = torch.tensor([1 + 1j, 2 - 0.5j], dtype=torch.complex64)

    def fit(b, m):
        op = mr.Coils(m, (2,)).N
        return mr.solve(mr.LeastSquares(op, b, 1), implicit=True, check=1).x

    def ref(b, m):
        power = m.square().sum(0)
        return b * power / (power.square() + 1)

    compare(fit, ref, [b, maps])


def test_public_sense_unshifted_maps_only():
    rng = torch.Generator().manual_seed(791)
    maps = torch.randn(4, 8, 8, generator=rng, dtype=torch.complex64)
    data = torch.randn(maps.shape, generator=rng, dtype=maps.dtype)
    mask = torch.arange(8)[:, None] % 2 == 0
    m = maps.clone().requires_grad_()
    task = mr.LeastSquares(mr.Sense(m, mask=mask), data, 1)
    # No phase multiplication to materialize the grouped cotangent view.
    fit = mr.solve(task, implicit=True, method="direct")
    (g,) = torch.autograd.grad(fit.x.abs().square().sum(), m, create_graph=True)
    (h,) = torch.autograd.grad(g, m, maps)
    fit = mr.solve(task, implicit=True, method="cg")
    (cg,) = torch.autograd.grad(fit.x.abs().square().sum(), m, create_graph=True)
    (ch,) = torch.autograd.grad(cg, m, maps)
    for result, ref in [(g, cg), (h, ch)]:
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)


def test_weight_gradient_reaches_null_direction():
    # The second column is zero, so a derivative projected through A.H
    # alone would incorrectly give zero for this loss.
    m = torch.tensor([[1.0, 0.0], [0.0, 0.0]], requires_grad=True)
    b = torch.tensor([0j, 1 + 0j])
    fit = mr.solve(mr.LeastSquares(mr.Mix(m, (2,)), b, 2), implicit=True)
    (g,) = torch.autograd.grad(fit.x[1].real, m)
    torch.testing.assert_close(g, torch.tensor([[0.0, 0.0], [0.0, 0.25]]))
