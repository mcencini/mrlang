"""Fixed-system recycling uses independent stopping and never changes CG pins."""

from functools import partial
from statistics import median
from time import perf_counter

import mrlang as mr
import pytest
import torch
from mrlang import _least_squares as ls
from test_rectangular_mri import acquisition


def task():
    a, b, matrix, eye = acquisition()
    other = torch.randn(
        b.shape, generator=torch.Generator().manual_seed(950), dtype=b.dtype
    )
    data = torch.stack((b, 2j * b, torch.zeros_like(b), other, b * 1e-6, b + other))
    return mr.LeastSquares(a, data, 0.5), matrix, eye


def recycled(problem, limit=2, **options):
    return mr.solve_many(
        problem, method="recycled_cg", recycle=limit, check=1, **options
    )


def test_separate_residuals_and_reuse():
    p, a, eye = task()
    old = p.data.clone()
    out = recycled(p)
    ref = torch.linalg.solve(
        a.mH @ a + p.damp**2 * eye, a.mH @ p.data.flatten(1).cdouble().T
    )
    for i, decision in enumerate(out):
        r = decision.result
        assert r.method == "recycled_cg" and r.converged
        assert r.adjoint_calls == r.forward_calls + 1
        assert decision.recycling.limit == 2 and decision.recycling.rank_used <= 2
        x = r.x.flatten().cdouble()
        b = p.data[i].flatten().cdouble()
        g = a.mH @ (a @ x - b) + p.damp**2 * x
        assert g.norm() <= 1e-5 * (a.mH @ b).norm()
        assert (x - ref[:, i]).norm() <= 5e-5 * ref[:, i].norm()
    torch.testing.assert_close(p.data, old)
    assert out[0].recycling.rank_used == 0
    assert out[1].recycling.action == "dependent"
    assert out[3].recycling.rank_used == 1
    assert out[-1].recycling.rank_used == 2
    assert all(out[i].result.iterations == 0 for i in (1, 2, 4, 5))
    assert recycled(p, 1)[3].recycling.action == "evicted oldest"


@pytest.mark.parametrize("method", ["cg", "lsqr", "lsmr"])
def test_independent_pins(method):
    p, _, _ = task()
    answers = mr.solve_many(p, method=method, check=1)
    for b, item in zip(p.data, answers, strict=True):
        expected = mr.solve(
            mr.LeastSquares(p.encoding, b, p.damp), method=method, check=1
        )
        assert item.recycling is None
        assert item.result.method == method
        assert item.result.iterations == expected.result.iterations
        torch.testing.assert_close(item.x, expected.x)


def test_lifetime_and_memory(monkeypatch):
    p, _, _ = task()
    cap = recycled(p)[0].peak_planned_bytes
    assert recycled(p, memory=cap)[0].result.state_bytes == cap
    with mr.memory(budget=cap - 1), pytest.raises(MemoryError):
        recycled(p, memory=2 * cap)
    sampling = p.encoding._factors()[0]
    source = sampling._spread.compact
    original = ls._cg

    def changed(*args):
        x = original(*args)
        source.logical_not_()
        return x

    with monkeypatch.context() as m:
        m.setattr(ls, "_cg", changed)
        with pytest.raises(RuntimeError, match="encoding"):
            recycled(p)
    # A fresh call starts a new space for the new operator.
    assert recycled(p)[0].recycling.rank_used == 0


def test_reorthogonalize_and_reject_near_dependence():
    from mrlang import _recycled_cg as rc

    a, _, matrix, _ = acquisition()
    rng = torch.Generator().manual_seed(912)
    x, y, z = torch.randn(3, *a.ishape, dtype=torch.complex64, generator=rng)
    basis = []
    for v in (x, y, z):
        assert rc._extend(basis, 3, v, a(v), 0.25) == "added"
    near = x + 1e-7 * y
    assert rc._extend(basis, 3, near, a(near), 0.25) == "dependent"
    q = torch.stack([v.flatten() for v, u in basis], dim=1)
    aq = torch.stack([u.flatten() for v, u in basis], dim=1)
    torch.testing.assert_close(matrix @ q, aq, rtol=1e-5, atol=1e-7)
    gram = aq.mH @ aq + 0.25 * (q.mH @ q)
    torch.testing.assert_close(
        gram, torch.eye(3, dtype=q.dtype), rtol=1e-12, atol=1e-12
    )


def test_unsupported_versions_and_forward_ad():
    a, b, _, _ = acquisition()
    p = mr.LeastSquares(a, torch.stack((b, b)), 0.5)
    ad = torch.autograd.forward_ad
    with torch.no_grad(), ad.dual_level():
        inputs = ad.make_dual(p.data, torch.ones_like(p.data))
        with pytest.raises(ValueError, match="fixed"):
            recycled(mr.LeastSquares(a, inputs, p.damp), 1)
    with torch.inference_mode():
        fixed = mr.Diagonal(torch.ones_like(b[0]))
        with pytest.raises(ValueError, match="versioned"):
            recycled(mr.LeastSquares(fixed, p.data[:, 0], p.damp), 1)


def test_rejections():
    p, _, _ = task()
    for limit in (0, -1, None, True, 6, 2.0):
        with pytest.raises(ValueError, match="recycle"):
            recycled(p, limit)
    for method in ("auto", "cg", "lsmr", "direct"):
        with pytest.raises(ValueError, match="explicit"):
            mr.solve_many(p, method=method, recycle=1)
    with pytest.raises(ValueError, match="precision"):
        recycled(p, precision="single")
    with pytest.raises(ValueError, match="positive"):
        recycled(mr.LeastSquares(p.encoding, p.data, 0))
    with pytest.raises(FloatingPointError, match="acquisition 0"):
        recycled(p, iters=1, accuracy=1e-7)
    with pytest.raises(ValueError, match="fixed"):
        recycled(mr.LeastSquares(p.encoding, p.data.requires_grad_(), p.damp))


def test_diagnostics():
    from test_field_split import problem as fields
    from test_problem_jacobi import problem as cartesian
    from test_screened_poisson import _small

    for problem, kind in (
        (fields(8), "schur"),
        (fields(8), "field_split"),
        (cartesian(), "jacobi"),
        (_small((7, 9), torch.float64), "two_level"),
    ):
        d = mr.solve(problem, method="cg", precond=kind, check=1, iters=300)
        assert d.preconditioner == kind
        assert d.result.converged and d.recycling is None
    assert (
        mr.solve(fields(8), precond="auto", check=1, iters=300).preconditioner
        == "schur"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    from test_problem_jacobi import problem as imaging

    p, _, _ = task()
    q = imaging()
    axis = torch.linspace(-1, 1, 64)
    q2 = q.encoding(torch.exp(-9 * ((axis[:, None] - 0.2) ** 2 + axis**2)).cfloat())
    related = torch.stack(
        [q.data, q2, q.data + q2, 1j * q2, 0.3 * q.data - 0.1j * q2, -q.data]
    )
    for name, problem in (
        ("span", p),
        (
            "independent",
            mr.LeastSquares(
                p.encoding,
                torch.randn(
                    p.data.shape,
                    dtype=p.data.dtype,
                    generator=torch.Generator().manual_seed(952),
                ),
                p.damp,
            ),
        ),
        ("six_coils", mr.LeastSquares(q.encoding, related, q.damp)),
    ):
        methods = [
            partial(mr.solve_many, problem, method="cg", check=1, iters=300),
            partial(recycled, problem, iters=300),
        ]
        times = [[], []]
        for i in range(10):
            for k in (i % 2, 1 - i % 2):
                start = perf_counter()
                out = methods[k]()
                if i:
                    times[k].append(1000 * (perf_counter() - start))
                if i == 9:
                    print(
                        name,
                        out[0].result.method,
                        median(times[k]),
                        out[0].peak_planned_bytes,
                        [d.result.iterations for d in out],
                        sum(
                            d.result.forward_calls + d.result.adjoint_calls for d in out
                        ),
                        max(
                            d.result.normal_residual
                            / (d.result.initial_normal_residual or 1)
                            for d in out
                        ),
                    )
