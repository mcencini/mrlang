"""Small independent checks for CPU elimination decisions (#259.04)."""

import mrlang as mr
import pytest
import torch
from torch.autograd import forward_ad


class TwoEcho(torch.nn.Module):
    """Two echoes with unit first echo and an unknown real ratio."""

    def forward(self, p):
        return torch.cat((torch.ones_like(p), p), -1)

    def jacobian(self, p):
        return torch.cat((torch.zeros_like(p), torch.ones_like(p)), -1).unsqueeze(-2)


def test_regularized_variable_projection():
    # For p real, eliminate a analytically. Solve the resulting strictly
    # convex 1-D objective by bisection, independently of the LM iterations.
    y = torch.tensor([[1 + 1j, 2 - 1j], [0.8 + 0.1j, -0.5 + 0.6j]])
    start = torch.tensor([0.1, -0.8])
    lam = 3.0
    p, a = mr.varpro(mr.SignalModel(TwoEcho()), y, start[:, None], lam=lam, iters=20)
    first, second = y.cdouble()
    energy = first.abs().square() + second.abs().square()
    lo, hi = start.double() - 1, start.double() + 1
    for _ in range(50):
        q = (lo + hi) / 2
        amp = (first + q * second) / (1 + q.square())
        slope = (amp.conj() * (q * amp - second)).real + lam * energy * (q - start)
        lo, hi = torch.where(slope < 0, q, lo), torch.where(slope < 0, hi, q)
    torch.testing.assert_close(p[:, 0].double(), q, rtol=0, atol=2e-4)
    torch.testing.assert_close(a.cdouble(), amp, rtol=2e-4, atol=2e-5)
    # Check the recovered amplitude at the returned parameter too.
    v = p[:, 0]
    torch.testing.assert_close(a, (y[0] + v * y[1]) / (1 + v.square()))


def test_identifiable_variable_projection_derivatives():
    # At zero residual the real Hessian is exactly the joint Gauss-Newton
    # normal in the three coordinates (p, Re a, Im a).
    p = torch.tensor([[0.5], [-0.25]], requires_grad=True)
    a = torch.tensor([1 + 0.5j, -0.5 + 0.75j])
    y = torch.stack([a, a * p.detach()[:, 0]]).requires_grad_()
    lam = 0.25
    signal = torch.stack([torch.ones_like(a), p[:, 0]], 1).cdouble()
    d = torch.stack([torch.zeros_like(a), a], 1).cdouble()
    j = torch.stack([d, signal, 1j * signal], 2)
    weight = lam * y.cdouble().abs().square().sum(0)
    h = (j.mH @ j).real
    h[:, 0, 0] += weight
    assert (torch.linalg.eigvalsh(h) > 0).all()
    model = mr.SignalModel(TwoEcho())
    dy, dp = y.detach().flip(0).conj(), p.detach().flip(0)
    rhs = (j.mH @ dy.T[..., None].cdouble()).real
    rhs[:, 0, 0] += weight * dp[:, 0]
    reference = torch.linalg.solve(h, rhs)[..., 0]
    with forward_ad.dual_level():
        inputs = forward_ad.make_dual(y, dy), forward_ad.make_dual(p, dp)
        out = mr.varpro(model, *inputs, lam=lam)
        dx, da = (forward_ad.unpack_dual(v).tangent for v in out)
        actual = torch.cat([dx, torch.view_as_real(da)], 1)
        torch.testing.assert_close(actual.double(), reference, rtol=2e-5, atol=1e-6)

    x, amp = mr.varpro(model, y, p, lam=lam)
    gx, ga = dp, a.conj()
    gy, gp = torch.autograd.grad((x, amp), (y, p), (gx, ga))
    cotangent = torch.cat([gx, torch.view_as_real(ga.resolve_conj())], 1)
    w = torch.linalg.solve(h, cotangent.double()[..., None])
    torch.testing.assert_close(
        gy.T.cdouble(), (j @ w.cdouble())[..., 0], rtol=2e-5, atol=1e-6
    )
    torch.testing.assert_close(
        gp[:, 0].double(), weight * w[:, 0, 0], rtol=2e-5, atol=1e-6
    )


def test_varpro_requires_image_domain_and_compatible_rows():
    p, y = torch.ones(3, 1), torch.ones(2, 3)
    model = mr.SignalModel(TwoEcho())
    for lam in (-1, float("nan"), 1e50, 1e-50):
        with pytest.raises(ValueError, match="lam"):
            mr.varpro(model, y, p, lam=lam)
    with pytest.raises(ValueError, match="iters"):
        mr.varpro(model, y, p, iters=-1)
    with pytest.raises(ValueError, match="real parameters"):
        mr.varpro(model, y, p.cfloat())
    with pytest.raises(ValueError, match="expected signal"):
        mr.varpro(model, torch.ones(3, 3), p)

    # A model can supply the right signal and still omit Jacobian columns.
    class Wrong(TwoEcho):
        def jacobian(self, p):
            return super().jacobian(p)[..., :1]

    with pytest.raises(ValueError, match="Jacobian"):
        mr.varpro(mr.SignalModel(Wrong()), y, p)
    seq = mr.MRF(torch.tensor([10.0, 20.0]), 12.0).operator(
        (3,), "T1", known={"T2": 80.0}
    )
    for images, x0 in [(y, p.T), (y[:1], torch.ones(seq.ishape))]:
        with pytest.raises(ValueError, match="sequence expects"):
            mr.varpro(seq, images, x0)
    encoded = mr.FFT(seq.oshape, axes=(1,)) @ seq
    with pytest.raises(TypeError, match="voxelwise"):
        mr.varpro(encoded, y, torch.ones(seq.ishape))


def test_fourier_coupling_requires_a_global_conditional_solve():
    # Fixed local signals and a common missing frequency. Even with a
    # nonzero first column everywhere, the amplitude block loses rank.
    weights = torch.tensor([[1.0, 0.5j], [0.5, 1.0], [1j, 0.25]])
    mask = torch.tensor([[[0.0, 1.0], [0.5, 0.75]]]).expand(3, 2, 2)
    mix = mr.Mix(weights, (2, 2, 2))
    op = mr.Sampling(mask, mix.oshape) @ mr.FFT(mix.oshape, axes=(1, 2)) @ mix
    f = torch.tensor([[-1, 1], [1, 1]], dtype=torch.float64) / 2**0.5
    design = torch.kron(weights.cdouble(), torch.kron(f, f)) * mask.flatten()[:, None]
    assert torch.linalg.matrix_rank(design[:, :4]) == 3
    with pytest.raises(ValueError, match="damping"):
        mr.field_split(op, damp=0, schur=True)
    damp = 0.5
    y = torch.randn(
        3, 2, 2, dtype=torch.complex64, generator=torch.Generator().manual_seed(259)
    )
    b = y.flatten().cdouble()
    augmented = torch.cat([design, damp * torch.eye(8)])
    target = torch.cat([b, torch.zeros(8)])
    full = torch.linalg.lstsq(augmented, target, driver="gelsd").solution
    # Recover the first field conditionally using the full spatial block.
    e, a = augmented.split(4, dim=1)
    g = e.mH @ e
    assert torch.linalg.eigvalsh(g).min() >= 0.24
    assert (g - g.diag().diag()).norm() > 0.1
    z0 = torch.linalg.solve(g, e.mH @ target)
    transfer = torch.linalg.solve(g, e.mH @ a)
    reduced = a.mH @ (a - e @ transfer)
    rhs = a.mH @ (target - e @ z0)
    x = torch.linalg.solve(reduced, rhs)
    conditional = torch.cat([z0 - transfer @ x, x])
    torch.testing.assert_close(conditional, full)
    # Off optimum, retain the reduced constant as well as both field terms.
    q = x.flip(0)
    cost = (a @ q + e @ (z0 - transfer @ q) - target).norm().square()
    constant = (target - e @ z0).norm().square()
    torch.testing.assert_close(
        cost, torch.vdot(q, reduced @ q - 2 * rhs).real + constant
    )
    # A local inverse does not solve the coupled equations.
    local = mr.field_split(op, damp=damp, schur=True)(op.H(y)).flatten()
    assert (local.cdouble() - full).norm() > 0.1 * full.norm()
    task = mr.LeastSquares(op, y, damp=damp)
    recovered = mr.solve(task, method="cg", precond="schur", check=1)
    torch.testing.assert_close(
        recovered.x.flatten().cdouble(), full, rtol=5e-5, atol=1e-5
    )
    with pytest.raises(ValueError, match="preconditioning"):
        mr.solve(task, method="cg", precond="schur", implicit=True)

    # Differentiate the full system via the supported unscaled solve.
    # The reference differentiates the conditional recovery, including
    # the dependence of the eliminated amplitude on the retained field.
    live = y.clone().requires_grad_()
    task = mr.LeastSquares(op, live, damp=damp)
    out = mr.solve(task, method="cg", implicit=True, accuracy=2e-6, check=1)
    gy = torch.autograd.grad(out.x.abs().square().sum(), live)[0]
    dz0 = torch.linalg.solve(g, e.mH)
    dx = torch.linalg.solve(reduced, a.mH - (a.mH @ e) @ dz0)
    jacobian = torch.cat([dz0 - transfer @ dx, dx])[:, : b.numel()]
    reference = 2 * jacobian.mH @ conditional
    torch.testing.assert_close(gy.flatten().cdouble(), reference, rtol=6e-5, atol=1e-5)


def test_affine_constraint_recovery_and_sensitivity():
    # Tie two amplitudes with prescribed difference c. The final row is
    # a penalty coupling an amplitude to a retained field, with nonzero target.
    rows = torch.tensor([[1, 0, 0.5j], [0, 2, -1], [1j, 0.5, 0], [0.5, 0, -0.5]])
    target = torch.tensor([1j, 0.5, -0.5j, 0.8], requires_grad=True)
    c = torch.tensor(0.75 + 0.25j, requires_grad=True)
    normal = torch.tensor([1, -1, 0], dtype=target.dtype)
    basis = torch.tensor([[2**-0.5, 0], [2**-0.5, 0], [0, 1]], dtype=target.dtype)
    damp = 0.5
    offset = normal * c / 2
    # Since basis is orthonormal and perpendicular to the offset, the
    # original damping contributes the same quadratic plus a constant.
    task = mr.LeastSquares(
        mr.Mix(rows @ basis, (2,)), target - rows @ offset, damp=damp
    )
    v = mr.solve(task, method="direct", implicit=True).x
    x = basis @ v + offset
    torch.testing.assert_close(normal @ x, c)

    # Independent KKT reference in all three original coordinates.
    a = rows.cdouble()
    h = a.mH @ a + damp**2 * torch.eye(3)
    kkt = torch.zeros(4, 4, dtype=a.dtype)
    kkt[:3, :3], kkt[3, :3], kkt[:3, 3] = h, normal, normal
    rhs = torch.cat([a.mH @ target.cdouble(), c[None].cdouble()])
    ref = torch.linalg.solve(kkt, rhs)[:3]
    torch.testing.assert_close(x.cdouble(), ref, rtol=2e-6, atol=3e-7)
    grads = [torch.autograd.grad(z.abs().square().sum(), (target, c)) for z in (x, ref)]
    torch.testing.assert_close(*grads, rtol=3e-6, atol=4e-7)
