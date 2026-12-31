"""Small synthetic MRI solver comparisons. Run as a script for timing."""

from statistics import median
from time import perf_counter

import mrlang as mr
import pytest
import torch


def _scan():
    n = 16
    i, j = torch.meshgrid(*[torch.arange(n) / n - 0.5] * 2, indexing="ij")
    image = (
        torch.exp(-14 * (i**2 + j**2))
        + (i.abs() < 0.15) * 0.25
        + ((i - 0.15) ** 2 + (j - 0.2) ** 2 < 0.01) * 0.4
    )
    coils = torch.stack(((1 + i) * torch.exp(2j * j), (1 - i) * torch.exp(-3j * j)))
    y = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(image * coils, dim=(1, 2)), norm="ortho"),
        dim=(1, 2),
    )
    mask = (i.abs() < 0.25) | ((torch.arange(n) % 3 == 0)[:, None])
    return i, j, y, mask


def _calibrate(ridge):
    i, j, y, mask = _scan()
    offsets = [(a, b) for a in range(-1, 2) for b in range(-1, 2) if a or b]
    fit = (i.abs() < 3 / 16) & (j.abs() < 3 / 16)
    src = torch.cat(
        [torch.roll(y, (a, b), (1, 2))[:, fit] for a, b in offsets]
    ).T.cdouble()
    dst = y[:, fit].T.cdouble()
    w = (
        torch.linalg.solve(
            src.mH @ src + ridge * src.norm() ** 2 / len(src.T) * torch.eye(len(src.T)),
            src.mH @ dst,
        )
        .T.reshape(2, -1, 2)
        .cfloat()
    )
    q = sum(
        w[:, k, :, None, None] * torch.exp(2j * torch.pi * (a * i + b * j))
        for k, (a, b) in enumerate(offsets)
    )
    f = mr.FFT(y.shape, axes=(1, 2))
    missing = mr.Sampling((~mask).float(), y.shape)
    mix = mr.Mix(torch.eye(2)[:, :, None, None] - q, y.shape, axis=0)
    defect = f @ mix @ f.H
    a = missing @ defect @ missing
    b = -missing(defect(y * mask))
    return a, b, y, mask, w, offsets


def _consistency(ridge):
    a, b, y, mask, w, offsets = _calibrate(ridge)
    # Independent physical shifts. Compress the dense check to missing sites.
    free = (~mask).expand_as(y)
    eye = torch.eye(y.numel(), dtype=torch.complex128)[free.flatten()].reshape(
        -1, *y.shape
    )
    batch = torch.cat((eye, (y * mask)[None]))
    predicted = sum(
        torch.einsum("dc,bcyx->bdyx", w[:, k].cdouble(), batch.roll(offset, (2, 3)))
        for k, offset in enumerate(offsets)
    )
    h = (batch - predicted)[:, free]
    return a, b, free, h[:-1].T, -h[-1]


def _solve(a, b, method):
    if method == "gmres":
        r = mr.gmres(a, b, restart=8, iters=300, tol=1e-5)
        return r.x, r.forward_calls, r.state_bytes, r.converged
    r = mr.least_squares(a, b, method=method, check=1, tol=2e-6, iters=300)
    return r.x, r.forward_calls + r.adjoint_calls, r.state_bytes, r.converged


def test_nonsymmetric_completion():
    a, b, free, h, g = _consistency(0.01)
    assert (h - h.mH).norm() > 0.1
    ref = torch.linalg.solve(h, g)
    x, calls, _, ok = _solve(a, b, "gmres")
    assert ok and not x[~free].count_nonzero()
    assert (h @ x[free].cdouble() - g).norm() <= 1e-5 * g.norm()
    assert (x[free].cdouble() - ref).norm() < 1e-4 * ref.norm()
    for method in ("lsqr", "lsmr"):
        _, other, _, _ = _solve(a, b, method)
        assert calls < other
    sla = pytest.importorskip("scipy.sparse.linalg")
    scipy_x, info = sla.gmres(h.numpy(), g.numpy(), restart=8, rtol=1e-11, maxiter=300)
    assert info == 0
    torch.testing.assert_close(torch.from_numpy(scipy_x), ref, rtol=1e-8, atol=1e-10)


def _constrained():
    i, j, y, mask = _scan()
    y = y[0] * mask
    # Positive penalty outside the expected support. Constraints are exact.
    weight = 0.1 + 3 * (i**2 + j**2)
    f = mr.FFT(y.shape, axes=(0, 1))
    u = mr.Sampling((~mask).float())
    w = mr.Diagonal(weight)
    normal = u @ f @ w @ f.H @ u
    n = y.shape[0]
    axis = torch.arange(n, dtype=torch.float64) - n // 2
    d = torch.exp(-2j * torch.pi * torch.outer(axis, axis) / n) / n**0.5
    rows = torch.kron(d, d)[mask.flatten()]
    zero = torch.zeros(len(rows), len(rows), dtype=rows.dtype)
    block = torch.cat(
        (torch.cat((weight.flatten().diag(), rows.mH), 1), torch.cat((rows, zero), 1))
    )
    data = torch.cat((torch.zeros(y.numel()), y[mask])).cdouble()

    def projected():
        rhs = -u(f(w(f.H(y))))
        z = mr.cg(normal, rhs, iters=300, check=1, tol=1e-6)
        image = f.H(y + u(z))
        return torch.cat((image.flatten(), -f(w(image))[mask])).cdouble()

    def minres():
        from scipy.sparse.linalg import LinearOperator, minres

        count = 0

        def product(v):
            nonlocal count
            count += 1
            q = torch.from_numpy(v).view(2, -1)
            z = torch.complex(q[0], q[1])
            x = z[: y.numel()].reshape_as(y)
            lam = torch.zeros_like(x)
            lam[mask] = z[y.numel() :]

            def freq(t, inverse):
                return torch.fft.fftshift(
                    (torch.fft.ifft2 if inverse else torch.fft.fft2)(
                        torch.fft.ifftshift(t), norm="ortho"
                    )
                )

            out = torch.cat(
                ((weight * x + freq(lam, True)).flatten(), freq(x, False)[mask])
            )
            return torch.cat((out.real, out.imag)).numpy()

        op = LinearOperator((2 * len(data),) * 2, matvec=product, dtype="float64")
        ans, info = minres(
            op, torch.cat((data.real, data.imag)).numpy(), rtol=1e-8, maxiter=300
        )
        assert info == 0
        real, imag = torch.from_numpy(ans).chunk(2)
        return torch.complex(real, imag), count

    return block, data, projected, minres


def test_indefinite_hard_constraints():
    h, g, projected, minres = _constrained()
    torch.testing.assert_close(h, h.mH)
    eig = torch.linalg.eigvalsh(h)
    assert eig.min() < 0 < eig.max()
    ref = torch.linalg.solve(h, g)

    def verify(z):
        assert (h @ z - g).norm() <= 1e-5 * g.norm()
        assert (z - ref).norm() < 1e-5 * ref.norm()

    verify(projected())
    pytest.importorskip("scipy.sparse.linalg")
    verify(minres()[0])


if __name__ == "__main__":
    from unittest.mock import patch

    from mrlang import _gmres

    def bench(call):
        elapsed = []
        for _ in range(6):
            start = perf_counter()
            result = call()
            elapsed.append(1000 * (perf_counter() - start))
        print(round(median(elapsed[1:]), 2), "ms", end=" ")
        return result

    if not hasattr(_gmres.solver_library("cpu"), "mrlang_cpu_gmres"):
        raise RuntimeError("rebuild CPU solvers to compare native GMRES")

    for ridge in (0.01, 1.0):
        a, b, free, h, g = _consistency(ridge)
        ref = torch.linalg.solve(h, g)
        for method in ("lsqr", "lsmr", "gmres_python", "gmres"):
            if method == "gmres_python":
                with patch.object(_gmres, "solver_library", return_value=None):
                    result = bench(lambda a=a, b=b: _solve(a, b, "gmres"))
            else:
                result = bench(lambda method=method, a=a, b=b: _solve(a, b, method))
            x, calls, state, ok = result
            z = x[free].cdouble()
            print(
                ridge,
                method,
                ok,
                calls,
                state,
                float((h @ z - g).norm() / g.norm()),
                float((z - ref).norm() / ref.norm()),
            )
    h, g, projected, minres = _constrained()
    z = bench(projected)
    print("projected CG", float((h @ z - g).norm() / g.norm()))
    z, count = bench(minres)
    print("MINRES", count, float((h @ z - g).norm() / g.norm()))


def test_last_scaling_cannot_recover_a_variable_basis():
    # A two-coil system with a different positive diagonal inverse per step.
    a = torch.tensor([[2, 1j], [1, 1]], dtype=torch.complex128)
    b = torch.tensor([1, 0], dtype=a.dtype)
    z0 = b  # First inverse is the identity.
    v = a @ z0
    v -= torch.vdot(b, v) * b
    v /= v.norm()
    last = torch.tensor([0.5, 2])
    z = torch.stack((z0, last * v), dim=1)
    y = torch.linalg.solve(a @ z, b)
    torch.testing.assert_close(a @ (z @ y), b)
    wrong = last * (y[0] * b + y[1] * v)
    assert (a @ wrong - b).norm() > 0.1
