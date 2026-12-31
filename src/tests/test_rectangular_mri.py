"""Small ill-conditioned Cartesian SENSE comparison with independent inverses."""

from statistics import median
from time import perf_counter

import mrlang as mr
import pytest
import torch


def _sample():
    n = 16
    i, j = torch.meshgrid(
        *[torch.arange(n, dtype=torch.float64) / n - 0.5] * 2, indexing="ij"
    )
    image = torch.exp(-18 * (i**2 + j**2)) + 0.3 * (
        (i + 0.12) ** 2 + (j - 0.15) ** 2 < 0.015
    )
    image = image * torch.exp(1j * (i + 0.75 * j))
    # Opposite halves have nearly parallel sensitivity vectors after folding.
    maps = torch.stack(
        [(1 + t * 0.02 * i) * torch.exp(1j * t * (j + 0.01 * i)) for t in (-1, 0, 1)]
    ).cfloat()
    mask = (torch.arange(n) % 2 == 0)[:, None]
    op = (
        mr.Sampling(mask, maps.shape)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps, image.shape)
    )

    def encode(x):
        axes = (-2, -1)
        shifted = torch.fft.ifftshift(x * maps, dim=axes)
        return mask * torch.fft.fftshift(
            torch.fft.fft2(shifted, dim=axes, norm="ortho"), dim=axes
        )

    noise = torch.randn(
        maps.shape, generator=torch.Generator().manual_seed(949), dtype=torch.complex128
    )
    data = (encode(image) + mask * (1e-5 * noise)).cfloat()
    return op, data, encode


def acquisition():
    op, data, encode = _sample()
    n = data.size(-1)
    eye = torch.eye(n * n, dtype=torch.complex128)
    matrix = encode(eye.view(n * n, 1, n, n)).flatten(1).T
    return op, data, matrix, eye


def systems():
    op, data, a, eye = acquisition()
    yield "alias", mr.LeastSquares(op, data, 0.01), a, eye
    # The leading axis is independent in these two systems. The middle
    # axis in the second one is coupled and must be solved as a whole.
    rng = torch.Generator().manual_seed(951)
    shape = (4, 3, 8)
    eye = torch.eye(96, dtype=torch.complex128)
    w = torch.rand(shape, generator=rng) + 0.25
    data = torch.randn(shape, dtype=torch.complex64, generator=rng)
    yield "diagonal", mr.LeastSquares(mr.Diagonal(w), data, 0.5), torch.diag(
        w.flatten().cdouble()
    ), eye
    m = torch.randn(6, 3, dtype=data.dtype, generator=rng)
    op = mr.Mix(m, shape, axis=1)
    data = torch.randn(op.oshape, dtype=data.dtype, generator=rng)
    block = torch.kron(m.cdouble(), torch.eye(8))
    yield "blocks", mr.LeastSquares(op, data, 0.5), torch.block_diag(
        *([block] * 4)
    ), eye


def reference(problem, a, eye):
    b = problem.data.cdouble().flatten()
    svd = torch.linalg.lstsq(
        torch.cat((a, problem.damp * eye)),
        torch.cat((b, b.new_zeros(len(eye)))),
        driver="gelsd",
    )
    sv = svd.singular_values
    return svd.solution, float(sv[0] / sv[-1])


def solve(problem, method):
    return mr.solve(problem, method=method, accuracy=1e-6, check=1, iters=300)


@torch.no_grad()
def compare(timing=False):
    for name, problem, a, eye in systems():
        target, condition = reference(problem, a, eye)
        b = problem.data.flatten().cdouble()
        rhs = a.mH @ b
        if name == "alias":
            assert condition > 100
        assert solve(problem, "auto").result.method == "direct"
        methods = (
            ("direct", "cg", "lsqr", "lsmr") if name == "alias" else ("direct", "cg")
        )
        results = {}
        for method in methods:
            decision = solve(problem, method)
            r = decision.result
            x = r.x.flatten().cdouble()
            residual = a @ x - b
            normal = (a.mH @ residual + problem.damp**2 * x).norm() / rhs.norm()
            error = (x - target).norm() / target.norm()
            assert r.method == method and r.converged
            assert normal <= 1e-6
            assert error < (0.01 if name == "alias" else 1e-4)
            results[method] = (
                r.iterations,
                r.forward_calls,
                r.adjoint_calls,
                r.state_bytes,
                decision.peak_planned_bytes,
                float(normal),
                float(error),
                float(residual.norm() / b.norm()),
            )
        if timing:
            samples = {k: [] for k in methods}
            for i in range(12):
                for method in methods[i % len(methods) :] + methods[: i % len(methods)]:
                    start = perf_counter()
                    solve(problem, method)
                    samples[method].append(1000 * (perf_counter() - start))
            for method in methods:
                print(
                    name, condition, method, *results[method], median(samples[method])
                )


def test_rectangular_mri():
    compare()


def test_square_shape_and_a_normal_do_not_certify_cg():
    # An upper triangular operator and its singular normal are different
    # systems. Neither is a positive definite equation for an auto solve.
    a = mr.Mix(torch.tensor([[1.0, 2.0], [0.0, 0.0]]), (2,))
    b = torch.tensor([1j, 1 + 0j])
    for op in (a, a.N):
        with pytest.raises(TypeError, match="expected a LeastSquares"):
            mr.solve(op)
    with pytest.raises(ValueError, match="positive damping"):
        mr.solve(mr.LeastSquares(a, b, 0), method="cg")

    # Explicit damping establishes positivity even for this rank-one A.
    task = mr.LeastSquares(a, b, 0.5)
    result = solve(task, "cg").result
    g = a.H(a(result.x) - b) + task.damp**2 * result.x
    assert g.norm() <= 1e-6 * a.H(b).norm()
    with pytest.raises(ValueError, match="precond"):
        mr.solve(task, method="cg", precond=lambda r: r)


def test_independent_scipy_solution():
    scipy = pytest.importorskip("scipy.sparse.linalg")
    _, problem, a, eye = next(systems())
    expected, _ = reference(problem, a, eye)
    got = scipy.lsmr(
        a.numpy(),
        problem.data.flatten().cdouble().numpy(),
        damp=problem.damp,
        atol=1e-13,
        btol=1e-13,
    )
    assert got[1] in (1, 2)
    torch.testing.assert_close(torch.from_numpy(got[0]), expected, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("kind", ["field", "screened"])
def test_coupled_and_masked_against_scipy(kind):
    import test_field_split as fields
    import test_screened_poisson as faces

    scipy = pytest.importorskip("scipy.sparse.linalg")
    if kind == "field":
        problem = fields.problem(complex_sampling=True)
        a, b = fields.dense(problem)
        precond = "schur"
        tol = 1e-5
    else:
        problem = faces._small((7, 9), torch.complex128)
        a = faces._dense(problem)[0].cdouble()
        b = torch.where(problem.active, problem.load, 0).flatten()
        precond = "two_level"
        tol = 1e-8
    ref, info = scipy.cg(a.numpy(), b.numpy(), rtol=1e-11, maxiter=500)
    assert info == 0
    expected = torch.from_numpy(ref)
    torch.testing.assert_close(expected, torch.linalg.solve(a, b), atol=1e-8, rtol=1e-8)
    for choice in (None, precond):
        r = mr.solve(
            problem, method="cg", precond=choice, accuracy=tol, check=1, iters=500
        ).result
        x = r.x.flatten().cdouble()
        assert (a @ x - b).norm() <= tol * b.norm()
        assert (x - expected).norm() < 1e-4 * expected.norm()


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare(timing=True)
