"""CPU screened face diffusion, geometric aggregation and checked PCG."""

from dataclasses import replace

import mrlang as mr
import pytest
import torch
from mrlang import _screened as s


def _dense(p):
    """Assemble by vertex pairs, including both faces of length-two cycles."""
    rows, cols = p.load.shape
    k = p.shift * torch.eye(rows * cols, dtype=torch.float64)
    w = torch.zeros((2, rows, cols), dtype=torch.float64)
    for i in range(rows):
        for j in range(cols):
            for a, (u, v) in enumerate(((i + 1, j), (i, j + 1))):
                if (u == rows or v == cols) and p.boundary[a] == "closed":
                    continue
                u, v = u % rows, v % cols
                if not (p.active[i, j] and p.active[u, v]):
                    continue
                if (u, v) == (i, j):
                    continue
                w[a, i, j] = p.weights[a, i, j]
                b = torch.zeros(rows * cols, dtype=torch.float64)
                b[i * cols + j], b[u * cols + v] = 1, -1
                k += w[a, i, j] * torch.outer(b, b)
    return k, w


def _small(shape, dtype):
    gen = torch.Generator().manual_seed(928)
    y = torch.randn(shape, dtype=dtype, generator=gen)
    w = torch.rand((2, *shape), dtype=y.real.dtype, generator=gen)
    active = torch.ones_like(y, dtype=torch.bool)
    active[0, 0] = False
    if shape[0] > 4 and shape[1] > 4:
        active[1, :4] = False
        w[1, 0, 1] = 0  # split (0,1) from (0,2) inside tile zero
    w[:, ~active] = torch.nan
    w[1, :, -1] = torch.nan  # closed boundary
    y[~active] = torch.nan
    return mr.ScreenedPoisson(
        y, w, shift=0.1, active=active, boundary=("periodic", "closed")
    )


@pytest.mark.parametrize("shape", [(7, 9), (1, 7), (2, 5), (9, 1)])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.complex64, torch.float64, torch.complex128]
)
def test_original_equation_and_unchanged_inputs(shape, dtype):
    p = _small(shape, dtype)
    inputs = p.load, p.weights, p.active
    originals = [t.clone() for t in inputs]
    k, _ = _dense(p)
    k = k.cdouble() if p.load.is_complex() else k
    b = torch.where(p.active, p.load, 0).flatten().to(k.dtype)
    expected = torch.linalg.solve(k, b)
    for pre in (None, "jacobi", "two_level"):
        r = mr.solve(p, method="cg", precond=pre, check=1, accuracy=1e-6).result
        assert r.x.dtype == dtype and r.preconditioner == pre
        assert not r.x[~p.active].count_nonzero()
        x = r.x.flatten().to(k.dtype)
        torch.testing.assert_close(x, expected, rtol=2e-5, atol=2e-5)
        assert r.residual == pytest.approx(float((k @ x - b).norm()))
        assert r.residual <= 1e-6 * b.norm()
        assert r.fine_products == (3 if pre == "two_level" else 1) * r.iterations + 1
        for t, old in zip(inputs, originals, strict=True):
            torch.testing.assert_close(t, old, equal_nan=True)


def test_connected_aggregates_and_symmetric_cycle():
    p = _small((7, 9), torch.complex128)
    k, w = _dense(p)
    labels, size = s._aggregates(p.active, w)
    assert (labels[~p.active] == size).all()
    assert labels[0, 1] != labels[0, 2] == labels[0, 3]
    assert labels[0, 2] != labels[2, 2]
    assert labels[2, 3] != labels[2, 4]
    # Materialize P only in the test. The omitted sentinel maps to zero.
    inject = torch.eye(size + 1, dtype=k.dtype)[labels.flatten(), :size]
    c = s._galerkin(labels, size, w, p.shift)
    torch.testing.assert_close(c, inject.T @ k @ inject)
    coarse = s._Coarse(labels, size, torch.linalg.cholesky(c))
    y = torch.nan_to_num(p.load)
    torch.testing.assert_close(coarse.restrict(y), inject.mH.cdouble() @ y.flatten())
    x = torch.arange(size).double() * (1 - 2j)
    torch.testing.assert_close(coarse.prolong(x).flatten(), inject.cdouble() @ x)
    diagonal = k.diagonal().reshape_as(y)
    scale = s._Scaling(diagonal, lambda z: p.shift * z + s._laplace(z, w), coarse)
    basis = torch.eye(k.size(0), dtype=k.dtype).reshape(-1, *y.shape)
    m = torch.stack([scale.op(v).flatten() for v in basis])
    torch.testing.assert_close(m, m.T)
    assert torch.linalg.eigvalsh(m).min() > 0


def _image(n, shift):
    axis = torch.linspace(-1, 1, n, dtype=torch.float64)
    i, j = torch.meshgrid(axis, axis, indexing="ij")
    active = (i**2 + 1.25 * j**2 < 0.95) & ((i - 0.2) ** 2 + (j - 0.3) ** 2 > 0.02)
    signal = torch.polar(torch.exp(-4 * (i**2 + j**2)) + (i.abs() < 0.3) * 0.25, i + j)
    y = signal + 0.1 * torch.randn(
        signal.shape, dtype=signal.dtype, generator=torch.Generator().manual_seed(928)
    )
    return mr.ScreenedPoisson(
        shift * y,
        torch.ones(2, dtype=torch.float64),
        shift=shift,
        boundary=("closed", "closed"),
        active=active,
    )


@pytest.mark.parametrize("shift,chosen", [(0.001, "two_level"), (1.0, None)])
def test_setup_and_fine_work(shift, chosen):
    p = _image(32, shift)
    results = [
        mr.solve(p, method="cg", precond=pre, iters=500, check=1, accuracy=1e-8).result
        for pre in (None, "jacobi", "two_level", "auto")
    ]
    plain, jacobi, coarse, auto = results
    assert auto.preconditioner == chosen
    assert coarse.state_bytes > jacobi.state_bytes > plain.state_bytes
    for r in results:
        torch.testing.assert_close(r.x, plain.x, atol=1e-7, rtol=1e-7)
        assert r.residual <= 1e-8 * r.initial_residual
    if chosen:
        assert coarse.fine_products < min(plain.fine_products, jacobi.fine_products)
    else:
        assert coarse.fine_products > plain.fine_products


def test_budget_and_pins(monkeypatch):
    p = _image(16, 0.01)
    answer = mr.solve(p, precond="auto", iters=300)
    assert answer.result.preconditioner == "two_level"
    assert answer.peak_planned_bytes == answer.result.state_bytes
    monkeypatch.setattr(
        s, "_galerkin", lambda *args: pytest.fail("allocated coarse matrix")
    )
    plain = mr.solve(p, iters=300)
    for cap in (plain.peak_planned_bytes, answer.peak_planned_bytes - 1):
        with mr.memory(budget=cap):
            with pytest.raises(MemoryError, match="budget"):
                mr.solve(p, method="cg", precond="two_level", memory="8MiB")
            fallback = mr.solve(p, precond="auto", iters=300)
            assert fallback.peak_planned_bytes <= cap
            assert fallback.result.preconditioner is None and fallback.refusals
    assert (
        mr.solve(p, precond="auto", optimize="memory", iters=300).result.preconditioner
        is None
    )
    with pytest.raises(MemoryError):
        mr.solve(p, memory=1)
    for kwargs in (
        dict(method="direct"),
        dict(precond="two_level"),
        dict(precision="single"),
        dict(implicit=True),
        dict(precond="schur"),
    ):
        with pytest.raises(ValueError):
            mr.solve(p, **kwargs)


def test_reject_unsafe_or_unconverged():
    p = _image(16, 0.01)

    def run(problem):
        return mr.solve(problem, method="cg", precond="two_level")

    for bad in (
        replace(p, shift=0),
        replace(p, weights=-p.weights),
        replace(p, load=p.load.clone().requires_grad_()),
        replace(p, boundary=("open", "closed")),
    ):
        with pytest.raises(ValueError):
            run(bad)
    with pytest.raises(ValueError, match="smaller coarse grid"):
        run(replace(p, weights=p.weights * 0))
    with pytest.raises(ValueError, match="poorly conditioned"):
        run(replace(p, shift=1e-18))
    with pytest.raises(RuntimeError, match="fine residual"):
        mr.solve(p, method="cg", precond="two_level", iters=1)
    with pytest.raises(RuntimeError, match="fine residual"):
        mr.solve(
            _small((7, 9), torch.float32),
            method="cg",
            precond="two_level",
            accuracy=1e-11,
        )
    zero = mr.solve(replace(p, active=p.active & False), precond="auto").result
    assert zero.iterations == zero.residual == 0 and not zero.x.count_nonzero()
