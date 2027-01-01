"""Finite CG against an independent Galerkin solve in a dense Krylov basis."""

import mrlang as mr
import pytest
import torch
from test_algebra import cplx


def projected(w, b, start, lam, steps):
    K = w.mH @ w + lam * torch.eye(w.shape[1], dtype=w.dtype)
    residual = b - K @ start
    basis = [residual]
    for _ in range(1, steps):
        basis.append(K @ basis[-1])
    V = torch.stack(basis, dim=1)
    return start + V @ torch.linalg.solve(V.mH @ K @ V, V.mH @ residual)


@pytest.mark.parametrize("steps", [1, 2, 3])
@pytest.mark.parametrize("every", [None, 1, 2, 5])
def test_krylov_curvature(steps, every, derivative_device):
    w = cplx(8, 6, seed=10) / 3
    b = cplx(2, 6, seed=11)
    start = cplx(2, 6, seed=12) / 4
    directions = (
        cplx(8, 6, seed=15),
        cplx(2, 6, seed=16),
        cplx(2, 6, seed=17),
        torch.tensor(0.3),
    )

    def products(matrix, rhs, x0, shift, dense):
        args = matrix, rhs, x0, shift
        for a in args:
            a.requires_grad_()
        if dense:
            x = torch.stack(
                [
                    projected(matrix, r, s, shift, steps)
                    for r, s in zip(rhs, x0, strict=True)
                ]
            )
        else:
            A = mr.Mix(matrix, (6,))
            x = mr.cg_steps(
                A.N, rhs, lam=shift, x0=x0, iters=steps, checkpoint_every=every
            )
        loss = (x[0] + 0.3j * x[1]).abs().square().mean()
        g = torch.autograd.grad(loss, args, create_graph=True)
        along = sum(
            (a.conj() * d.to(a)).real.sum() for a, d in zip(g, directions, strict=True)
        )
        return x, *g, *torch.autograd.grad(along, args)

    want = products(
        w.cdouble(),
        b.cdouble(),
        start.cdouble(),
        torch.tensor(0.8, dtype=torch.float64),
        True,
    )
    got = products(
        w.to(derivative_device),
        b.to(derivative_device),
        start.to(derivative_device),
        torch.tensor(0.8, device=derivative_device),
        False,
    )
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=2e-4, rtol=3e-4)


def test_one_step_and_zero_shift_tangent():
    b = cplx(6, seed=10)
    n = mr.Diagonal(torch.arange(1.0, 7.0))
    fw = torch.autograd.forward_ad
    with fw.dual_level():
        lam = fw.make_dual(torch.tensor(0.0), torch.tensor(1.0))
        x = mr.cg_steps(n, b, lam=lam, iters=1)
        value, tangent = fw.unpack_dual(x)
    alpha = b.abs().square().sum() / (b.abs().square() * torch.arange(1.0, 7.0)).sum()
    torch.testing.assert_close(value, alpha * b)
    torch.testing.assert_close(tangent, -alpha.square() * b)


def test_breakdown_and_invalid_controls(derivative_device):
    b = torch.ones(4, dtype=torch.complex64, device=derivative_device)
    n = mr.Identity((4,))
    with pytest.raises(ArithmeticError, match="step 2"):
        mr.cg_steps(n, b, iters=2)
    with pytest.raises(ArithmeticError, match="curvature"):
        mr.cg_steps(mr.Diagonal(-torch.ones_like(b.real)), b, iters=1)
    for k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="iters"):
            mr.cg_steps(n, b, iters=k)
    for lam in (-1.0, float("nan"), b.real.new_tensor([1.0])):
        with pytest.raises(ValueError, match="lam"):
            mr.cg_steps(n, b, iters=1, lam=lam)
    with pytest.raises(ValueError, match="x0"):
        mr.cg_steps(n, b, iters=1, x0=b[:2])


def test_steps_match_native_and_keep_start_gradient():
    w = torch.linspace(0.1, 2.0, 20)
    n = mr.Diagonal(w)
    b = cplx(20, seed=18)
    start = cplx(20, seed=20).requires_grad_()
    direction = cplx(20, seed=19)
    opts = dict(iters=2, lam=0.4)
    x = mr.cg_steps(n, b, x0=start, **opts)
    native = mr.cg(n, b, x0=start.detach(), **opts)
    torch.testing.assert_close(x, native, atol=2e-6, rtol=2e-5)
    gradient = torch.autograd.grad(x.abs().square().mean(), start)[0]
    step = 0.002

    def loss(offset):
        y = mr.cg_steps(n, b, x0=start.detach() + offset * direction, **opts)
        return y.abs().square().mean()

    slope = (loss(step) - loss(-step)) / (2 * step)
    assert slope.abs() > 0.001
    torch.testing.assert_close(
        (gradient.conj() * direction).real.sum(), slope, atol=5e-5, rtol=0.003
    )


def test_weight_tangent_inside_no_grad():
    fw = torch.autograd.forward_ad
    w = torch.arange(1.0, 7.0, requires_grad=True)
    b = torch.arange(2.0, 8.0).cfloat()
    with fw.dual_level():
        n = mr.Diagonal(fw.make_dual(w, torch.ones_like(w)))
        expected = mr.cg_steps(n, b, lam=0.1, iters=2)
        with torch.no_grad():
            got = mr.cg_steps(n, b, lam=0.1, iters=2)
        assert not got.requires_grad
        tangent = fw.unpack_dual(got).tangent
        assert tangent is not None
        torch.testing.assert_close(tangent, fw.unpack_dual(expected).tangent)


@pytest.mark.parametrize("shape", [(), (2, 3)])
def test_scalar_normal_double_shift(shape):
    b = torch.full(shape, 1 + 2j, dtype=torch.complex64)
    shift = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    x = mr.cg_steps(mr.Identity(()), b, iters=1, lam=shift)
    torch.testing.assert_close(x, b / 1.1)
    (g,) = torch.autograd.grad(x.real.sum(), shift)
    torch.testing.assert_close(g, -b.numel() / (1 + shift) ** 2, rtol=1e-6, atol=1e-7)


def test_checkpoint_only_weights_and_saved_storage(derivative_device):
    w = torch.linspace(0.1, 2.0, 256).to(derivative_device).requires_grad_()
    b = cplx(256, seed=30).to(derivative_device)

    def run(every):
        saved = {}

        def keep(t):
            storage = t.untyped_storage()
            if t.device == b.device:
                saved[storage.data_ptr()] = storage.nbytes()
            return t.detach()

        normal = mr.Diagonal(w).N
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            x = mr.cg_steps(normal, b, iters=8, lam=0.1, checkpoint_every=every)
        (g,) = torch.autograd.grad(x.abs().square().mean(), w)
        assert x.device == g.device == b.device
        return x, g, sum(saved.values())

    x, g, total = run(None)
    y, h, kept = run(4)
    torch.testing.assert_close(y, x)
    torch.testing.assert_close(h, g)
    assert 0 < kept < total


def test_checkpoint_rejects_bad_interval_and_forward_mode(derivative_device):
    n = mr.Identity((4,))
    b = cplx(4, seed=31).to(derivative_device)
    for k in (0, -1, True, 0.5):
        with pytest.raises(ValueError, match="checkpoint_every"):
            mr.cg_steps(n, b, iters=1, checkpoint_every=k)
    with torch.autograd.forward_ad.dual_level():
        with pytest.raises(NotImplementedError, match="reverse mode"):
            mr.cg_steps(n, b, iters=1, checkpoint_every=1)


@pytest.mark.parametrize("every", [None, 1, 2])
@pytest.mark.parametrize("steps", [1, 3])
def test_trainable_preconditioner(steps, every, derivative_device):
    matrix = cplx(8, 6, seed=91) / 3
    scale = torch.linspace(0.5, 1.3, 6)
    b = cplx(2, 6, seed=92)
    direction = torch.linspace(-0.4, 0.3, 6)

    def products(w, s, rhs, dense):
        args = w, s, rhs
        for a in args:
            a.requires_grad_()
        if dense:
            K = w.mH @ w + 0.8 * torch.eye(6, dtype=w.dtype)
            # Galerkin projection onto span(P b, P K P b, ...).
            basis = [s * rhs]
            for _ in range(1, steps):
                basis.append(s * (basis[-1] @ K.T))
            V = torch.stack(basis, dim=-1)
            x = (V @ torch.linalg.solve(V.mH @ K @ V, V.mH @ rhs[..., None])).squeeze(
                -1
            )
        else:
            A = mr.Mix(w, (6,))
            x = mr.cg_steps(
                A.N,
                rhs,
                lam=0.8,
                iters=steps,
                precond=mr.Diagonal(s),
                checkpoint_every=every,
            )
        loss = (x[0] + 0.3j * x[1]).abs().square().mean()
        g = torch.autograd.grad(loss, args, create_graph=True)
        return x, *g, *torch.autograd.grad((g[1] * direction.to(g[1])).sum(), args)

    expected = products(matrix.cdouble(), scale.double(), b.cdouble(), True)
    got = products(
        matrix.to(derivative_device),
        scale.to(derivative_device),
        b.to(derivative_device),
        False,
    )
    assert got[2].norm() > 1e-4
    for result, ref in zip(got, expected, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=5e-5, rtol=3e-4)


def test_pcg_weight_tangent_and_native_result():
    fw = torch.autograd.forward_ad
    n = mr.Diagonal(torch.linspace(1.0, 4.0, 8))
    b = cplx(8, seed=23)
    scale = torch.linspace(0.4, 1.2, 8)
    d = torch.linspace(0.5, -0.5, 8)

    def solve(s):
        return mr.cg_steps(n, b, lam=0.1, iters=2, precond=mr.Diagonal(s))

    with fw.dual_level():
        p = mr.Diagonal(fw.make_dual(scale, d))
        with torch.no_grad():
            x = mr.cg_steps(n, b, lam=0.1, iters=2, precond=p)
        value, tangent = fw.unpack_dual(x)
    native = mr.cg(n, b, lam=0.1, iters=2, precond=mr.Diagonal(scale))
    torch.testing.assert_close(value, native, atol=3e-6, rtol=2e-5)
    step = 0.002
    difference = (solve(scale + step * d) - solve(scale - step * d)) / (2 * step)
    torch.testing.assert_close(tangent, difference, atol=2e-4, rtol=2e-3)


def test_preconditioner_guards(derivative_device):
    n = mr.Identity((4,))
    b = cplx(4, seed=31).to(derivative_device)
    with pytest.raises(TypeError, match="precond"):
        mr.cg_steps(n, b, iters=1, precond="auto")
    with pytest.raises(ValueError, match="precond"):
        mr.cg_steps(n, b, iters=1, precond=mr.Identity((2,)))
    with pytest.raises(ArithmeticError, match="step 1"):
        mr.cg_steps(n, b, iters=1, precond=mr.Diagonal(-torch.ones_like(b.real)))


@pytest.mark.parametrize("scale, steps", [(1.0, 14), (1e-10, 2)])
@pytest.mark.parametrize("every", [None, 1])
def test_small_residual_products(scale, steps, every, derivative_device):
    # By homogeneity, H of ||x(b)||² applied to b equals the gradient.
    # An unscaled finite Krylov reference avoids tiny normal equations.
    d = torch.linspace(0.75, 1.25, 20)
    v = torch.complex(0.7 + d, d.flip(0))
    b = (scale * v).to(derivative_device).requires_grad_()
    x = mr.cg_steps(
        mr.Diagonal(d.to(derivative_device)),
        b,
        lam=0.05,
        iters=steps,
        checkpoint_every=every,
    )
    (g,) = torch.autograd.grad(x.abs().square().sum(), b, create_graph=True)
    (hv,) = torch.autograd.grad(g, b, v.to(b))
    rhs = v.cdouble().requires_grad_()
    if steps == 2:
        out = projected(
            d.double().sqrt().diag().cdouble(), rhs, torch.zeros_like(rhs), 0.05, steps
        )
    else:
        out = rhs / (d.double() + 0.05)
    (expected,) = torch.autograd.grad(out.abs().square().sum(), rhs)
    torch.testing.assert_close(hv.cpu().cdouble(), expected, rtol=4e-5, atol=2e-6)
