"""Direct temporal coefficient solves against complex128 Fourier matrices."""

import mrlang as mr
import pytest
import torch
from test_encoding_solve import compare
from test_trainable_nufft_solve import inputs, matrix

OPTS = dict(toeplitz=False, tolerance=1e-6, upsampling=2)


def basis_values():
    return torch.tensor(
        [[0.3, 0.7j, -0.4], [0.4j, -0.3, 0.2 + 0.1j]], dtype=torch.complex64
    )


def dense(m, k, w, basis):
    f = matrix(k, m.shape[-2:])
    # row (coil, frame, sample), column (coefficient, voxel)
    rows = basis.reshape(len(basis), k.size(0), -1).expand(-1, *k.shape[:-1])
    v = (rows * w).flatten(1).T
    return torch.einsum("cp,sp,sj->csjp", m.flatten(1), f, v).reshape(
        -1, len(basis) * f.size(1)
    )


def ref(b, m, k, w, basis):
    a = dense(m, k, w, basis)
    return torch.linalg.solve(
        a.mH @ a + 9 * torch.eye(a.size(1)), a.mH @ b.flatten()
    ).reshape(len(basis), 3, 4)


def solve(a, b):
    return mr.solve(mr.LeastSquares(a, b, 3), implicit=True, accuracy=3e-6, check=1).x


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("convolution", [False, True])
def test_joint_temporal(sampled, convolution):
    b, m, k, w = inputs()
    basis = basis_values()
    if sampled:
        basis = basis.real[..., None] * torch.linspace(0.5, 1.0, 5)

    def fit(b, m, k, w, basis):
        opts = dict(OPTS, toeplitz=convolution, psf_tolerance=1e-6, psf_upsampling=2)
        return solve(mr.Sense(m, traj=k, basis=basis, weights=w, **opts), b)

    compare(fit, ref, [b, m, k, w, basis])


def test_basis_only():
    b, m, k, _ = inputs()

    def fit(b, v):
        return solve(mr.NUFFT(k, (2, 3, 4), basis=v, **OPTS), b)

    def direct(b, v):
        return ref(b, torch.ones_like(m[:1]).cdouble(), k.double(), 1, v)

    compare(fit, direct, [b[0], basis_values()])


@pytest.mark.parametrize("convolution", [False, True])
def test_data_only_mixed_orders(convolution):
    b, m, k, w = inputs()
    basis = basis_values()
    op = mr.Sense(
        m,
        traj=k,
        basis=basis,
        weights=w,
        **dict(OPTS, toeplitz=convolution, psf_tolerance=1e-6, psf_upsampling=2),
    )

    def fit(b):
        return solve(op, b)

    def direct(b):
        return ref(b, m.cdouble(), k.double(), w.cdouble(), basis.cdouble())

    compare(fit, direct, [b])


@pytest.mark.parametrize("target", ["data", "basis", "maps"])
def test_changed_basis_invalidates_backward(target):
    b, m, k, w = inputs()
    basis = basis_values().requires_grad_(target == "basis")
    m.requires_grad_(target == "maps")
    b.requires_grad_(target == "data")
    a = mr.Sense(m, traj=k, basis=basis, weights=w, **OPTS)
    x = solve(a, b)
    with torch.no_grad():
        basis.mul_(0.75)
    with pytest.raises(RuntimeError, match="modified|replaced"):
        x.real.sum().backward()
    y = solve(a, b)
    expected = ref(b.cdouble(), m.cdouble(), k.double(), w.cdouble(), basis.cdouble())
    torch.testing.assert_close(y.cdouble(), expected, atol=1e-5, rtol=1e-4)
    y.real.sum().backward()
    grad = dict(data=b, basis=basis, maps=m)[target].grad
    assert grad.isfinite().all() and grad.norm() > 0


def test_coefficient_budget_and_guards():
    b, m, k, w = inputs()
    basis = basis_values().requires_grad_()

    def task(v):
        return mr.LeastSquares(mr.Sense(m, traj=k, basis=v, weights=w, **OPTS), b, 3)

    cap = 4 * len(basis) * m[0].nbytes + b.nbytes
    with pytest.raises(MemoryError):
        mr.solve(task(basis), implicit=True, memory=cap - 1)
    out = mr.solve(task(basis), implicit=True, memory=cap)
    assert out.peak_planned_bytes == cap and out.result.method == "cg"
    with pytest.raises(ValueError, match="finite"):
        mr.solve(task(basis * float("nan")), implicit=True)
    with pytest.raises(ValueError, match="FP32"):
        mr.solve(task(basis.cdouble()), implicit=True)


@pytest.mark.parametrize("convolution", [False, True])
def test_zero_basis_has_nonzero_sensitivity(convolution):
    b, m, k, w = inputs()

    def fit(basis):
        opts = dict(OPTS, toeplitz=convolution, psf_tolerance=1e-6, psf_upsampling=2)
        return solve(mr.Sense(m, traj=k, basis=basis, weights=w, **opts), b)

    def direct(basis):
        return ref(b.cdouble(), m.cdouble(), k.double(), w.cdouble(), basis)

    # A zero acquisition operator gives a stationary zero primal but
    # the partial of A.H b with respect to a basis entry remains nonzero.
    compare(fit, direct, [torch.zeros_like(basis_values())])
