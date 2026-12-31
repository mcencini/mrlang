"""One complex coupled equation, distinct finite and converged derivatives."""

import mrlang as mr
import pytest
import torch
from test_algebra import cplx
from test_encoding_solve import compare


def _case():
    return (
        cplx(8, 6, seed=910) / 3,
        cplx(6, seed=911),
        torch.tensor(0.7),
        cplx(6, seed=912) / 5,
        torch.linspace(0.4, 1.3, 6),
    )


def _finite(w, b, lam, start, scale, *, every=None):
    return mr.cg_steps(
        mr.Mix(w, b.shape).N,
        b,
        iters=2,
        x0=start,
        precond=mr.Diagonal(scale),
        lam=lam,
        checkpoint_every=every,
    )


def _matrix(w, lam):
    return w.mH @ w + lam * torch.eye(w.size(1), dtype=w.dtype)


def _projected(w, b, lam, start, scale):
    # Independent Galerkin solve in span(P r0, P K P r0).
    k = _matrix(w, lam)
    r = b - k @ start
    u = scale * r
    v = torch.stack((u, scale * (k @ u)), dim=1)
    return start + v @ torch.linalg.solve(v.mH @ k @ v, v.mH @ r)


def test_finite_joint_products():
    compare(_finite, _projected, _case())


@pytest.mark.parametrize("every", [None, 1, 2])
def test_finite_dependencies_differ_from_converged(every):
    w, b, lam, start, scale = _case()
    n, p = mr.Mix(w, b.shape).N, mr.Diagonal(scale)
    native = mr.cg(n, b, lam=lam, x0=start, precond=p, iters=2)
    args = [v.requires_grad_() for v in (w, b, lam, start, scale)]
    x = _finite(*args, every=every)
    torch.testing.assert_close(x, native, atol=2e-6, rtol=2e-5)
    g = cplx(6, seed=913)
    grads = torch.autograd.grad(x, args, g)
    z = _projected(
        w.cdouble(), b.cdouble(), lam.double(), start.cdouble(), scale.double()
    )
    reference = torch.autograd.grad(z, args, g.cdouble())
    for actual, expected in zip(grads, reference, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    # Dropping either dependency or substituting a converged pullback fails.
    k = _matrix(w.cdouble(), lam.double())
    full = torch.linalg.solve(k, b.cdouble())
    db = torch.linalg.solve(k.mH, g.cdouble())
    assert grads[3].norm() > 0.01 and grads[4].norm() > 0.01
    assert (x - full).norm() > 0.01
    assert (grads[1] - db).norm() > 0.01


@pytest.mark.parametrize("solver", ["cg", "gmres"])
def test_same_system_converged(solver):
    w, b, lam, _, scale = _case()
    p = mr.Diagonal(scale)

    def fit(w, b, lam):
        if solver == "cg":
            return mr.cg(
                mr.Mix(w, b.shape).N, b, lam=lam, precond=p, iters=60, tol=1e-7, check=1
            )
        return mr.gmres(
            mr.Mix(_matrix(w, lam), b.shape),
            b,
            iters=60,
            restart=6,
            tol=2e-6,
            implicit=True,
        ).x

    compare(fit, lambda w, b, lam: torch.linalg.solve(_matrix(w, lam), b), (w, b, lam))


@pytest.mark.parametrize("every", [None, 1, 2])
@pytest.mark.parametrize("source", ["normal", "preconditioner", "shift"])
def test_changed_trace_inputs(every, source):
    w, b, lam, start, scale = _case()
    # Sources of derived weights can diverge from their materialized copies.
    n, p = mr.Mix(w, b.shape).N, mr.Diagonal(scale)
    b.requires_grad_()

    def solve():
        return mr.cg_steps(
            n, b, lam=lam, x0=start, precond=p, iters=3, checkpoint_every=every
        )

    x = solve()
    g = torch.ones_like(b)
    torch.autograd.grad(x, b, g, retain_graph=True)
    {"normal": w, "preconditioner": scale, "shift": lam}[source].add_(0.1)
    # Renew the operator through a separate fresh call before old replay.
    fresh = solve()
    torch.autograd.grad(fresh, b, g)
    with pytest.raises(RuntimeError, match=source):
        torch.autograd.grad(x, b, g)


@pytest.mark.parametrize("method", ["lsmr", "lsqr", "cg", "gmres"])
def test_no_implicit_or_automatic_substitute_for_finite_trace(method):
    w, b, lam, _, _ = _case()
    a = mr.Mix(_matrix(w, lam), b.shape)

    def run(values, implicit):
        if method == "gmres":
            return mr.gmres(a, values, restart=1, iters=1, implicit=implicit)
        return mr.least_squares(
            a, values, method=method, damp=0.5, check=1, iters=1, implicit=implicit
        )

    fixed = run(b, False)
    assert not fixed.converged and fixed.iterations == 1
    with pytest.raises(ValueError, match="fixed"):
        run(b.requires_grad_(), False)
    with pytest.raises(RuntimeError, match="did not converge"):
        run(b, True)
    zero = torch.zeros_like(b, requires_grad=True)
    x = run(zero, True).x
    with pytest.raises(RuntimeError, match="did not converge"):
        torch.autograd.grad(x, zero, b)
    with (
        torch.autograd.forward_ad.dual_level(),
        pytest.raises(RuntimeError, match="did not converge"),
    ):
        run(torch.autograd.forward_ad.make_dual(zero, b.detach()), True)


# CG: its product, and the encoding and its adjoint for the measure on either side, which
# are not held in between.
@pytest.mark.parametrize("method,programs", [("lsmr", 2), ("lsqr", 2), ("cg", 5)])
def test_programs_and_memory_per_solve(method, programs, monkeypatch):
    from mrlang import _native

    w, _, _, _, _ = _case()
    b = cplx(8, seed=914).requires_grad_()
    a = mr.Mix(w, (6,))
    image, data = w.size(1) * w.element_size(), b.nbytes

    def size(n, m):
        return {"lsmr": 5 * n + 2 * m, "lsqr": 4 * n + 2 * m, "cg": 4 * n + m}[method]

    forward, backward = size(image, data), size(data, image)
    calls = []
    bind = _native.Program

    def program(op, pool):
        calls.append(op)
        return bind(op, pool)

    monkeypatch.setattr(_native, "Program", program)

    def solve(cap):
        return mr.least_squares(
            a,
            b,
            damp=1.0,
            tol=2e-6,
            check=1,
            implicit=True,
            method=method,
            max_state_bytes=cap,
        )

    with pytest.raises(MemoryError):
        solve(forward - 1)
    assert not calls
    short = solve(backward - 1)
    assert len(calls) == programs
    with pytest.raises(MemoryError):
        torch.autograd.grad(short.x, b, torch.ones_like(short.x))
    assert len(calls) == programs
    calls.clear()
    result = solve(backward)
    assert result.state_bytes == forward and result.iterations > 1
    assert len(calls) == programs
    (g,) = torch.autograd.grad(result.x, b, torch.ones_like(result.x))
    assert len(calls) == 2 * programs
    reference = torch.linalg.solve(_matrix(w.cdouble(), 1), w.mH.cdouble())
    expected = reference.mH @ torch.ones_like(result.x, dtype=reference.dtype)
    torch.testing.assert_close(g.cdouble(), expected, rtol=2e-5, atol=2e-6)
