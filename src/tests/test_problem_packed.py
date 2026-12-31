"""Automatic CPU selection for packed Hermitian imaging blocks."""

import json

import mrlang as mr
import pytest
import torch
from mrlang import _least_squares
from test_problem_grad import check_derivatives


def problem(n=3, sites=5, shared=False):
    rng = torch.Generator().manual_seed(259)
    w = torch.randn(n, n, 1 if shared else sites, generator=rng, dtype=torch.complex64)
    w = w + w.transpose(0, 1).conj()
    # Order the triangle independently of MRLang's packing routines.
    triangle = torch.stack([w[i, j] for j in range(n) for i in range(j + 1)])
    a = mr.Mix(triangle.expand(-1, sites), (n, sites), packed=True)
    b = torch.randn(a.oshape, generator=rng, dtype=w.dtype)
    return w, a, b


def test_packed_fourier_axes_and_derivatives():
    w, mix, b = problem()
    transform = mr.FFT(mix.ishape, axes=1, centred=False)
    op = transform.H @ mix @ transform
    # Small reference in the original coordinates. The spatially varying
    # field matrices need not commute with the Fourier axes.
    eye = torch.eye(5, dtype=torch.complex128)
    f = torch.kron(torch.eye(3), torch.fft.fft(eye, norm="ortho"))
    dense = torch.einsum("ijt,tu->itju", w.cdouble(), eye).reshape(15, 15)
    out = check_derivatives(op, b, f.mH @ dense @ f, 0.5)
    assert out.result.method == "direct" and "packed" in out.result.reason
    assert out.adjoint_tile == out.tile and out.precision == "double"


@pytest.mark.parametrize("shared", [False, True])
def test_packed_selection_and_budget(shared, monkeypatch):
    w, a, b = problem(shared=shared)
    task = mr.LeastSquares(a, b, 1.0)
    full = mr.solve(task)
    assert full.result.method == "direct"
    reference = mr.solve(
        mr.LeastSquares(mr.Mix(w.expand(3, 3, 5), a.ishape), b, 1.0),
        method="direct",
        precision="single",
        optimize="memory",
    )
    opts = dict(precision="single", optimize="memory")
    cap = mr.solve(task, **opts).peak_planned_bytes
    assert cap == reference.peak_planned_bytes + w.nbytes
    offered = mr.solve(task, memory=cap)
    assert offered.tile == 1 and offered.precision == "single"
    torch.testing.assert_close(offered.x, reference.x)

    # No expansion for tight iteration or explicit method pins.
    def forbidden(*args):
        pytest.fail("unbudgeted local expansion")

    monkeypatch.setattr(_least_squares, "_expand_packed", forbidden)
    with pytest.raises(MemoryError, match="Mix"):
        mr.solve(task, memory=cap - 1, **opts)
    low = mr.solve(task, memory=cap - 1, check=1)
    assert low.refusals and low.result.method != "direct"
    for method in ("cg", "lsmr", "lsqr"):
        d = mr.solve(task, method=method, check=1)
        assert d.result.method == method
        torch.testing.assert_close(d.x, reference.x, rtol=2e-4, atol=2e-5)


def test_packed_rejections_and_replay():
    _, a, b = problem()
    task = mr.LeastSquares(a, b, 1.0)
    policy = mr.tune_solve(task, rounds=3, check=1, method="direct")
    export = json.loads(json.dumps(policy.export()))
    replay = mr.load_solve_plan(a, export).solve(b)
    assert replay.result.method == "direct"
    torch.testing.assert_close(replay.x, policy.solve(b).x)
    with pytest.raises(ValueError, match="unitary"):
        mr.solve(mr.LeastSquares(mr.Diagonal(torch.ones_like(b)) @ a, b, 1.0))
    y = b.clone().requires_grad_()
    out = mr.solve(mr.LeastSquares(a, y, 1.0), implicit=True)
    a.weights[0, 0] += 1j
    with pytest.raises(ValueError, match="real diagonal"):
        mr.solve(task)
    with pytest.raises(RuntimeError, match="modified"):
        out.x.abs().sum().backward()


def test_packed_one_global_block_stays_matrix_free():
    _, a, b = problem(sites=1)
    task = mr.LeastSquares(a, b, 1.0)
    with pytest.raises(ValueError, match="independent local"):
        mr.solve(task, method="direct")
    out = mr.solve(task, check=1)
    assert out.result.method != "direct" and "independent local" in out.refusals[0]


def test_real_packed_nonleading_axis():
    packed = torch.tensor([2.0, -0.5, -1.0])
    op = mr.Mix(packed, (4, 2, 3), axis=1, packed=True)
    b = torch.arange(24).reshape(op.oshape).cfloat()
    out = mr.solve(mr.LeastSquares(op, b, 0.5))
    h = torch.tensor([[2.0, -0.5], [-0.5, -1.0]], dtype=torch.complex128)
    expected = torch.linalg.solve(h @ h + 0.25 * torch.eye(2), h @ b.cdouble())
    assert out.result.method == "direct"
    torch.testing.assert_close(out.x.cdouble(), expected, rtol=2e-5, atol=2e-6)


def test_packed_multiple_acquisitions():
    w, op, b = problem()
    data = torch.stack([b, b * 1e-4j, -b.conj(), torch.zeros_like(b)])
    task = mr.LeastSquares(op, data, 1.0)
    # Acquisitions share only the original local factors. The extra axis
    # must not reinterpret a packed triangle as a rectangular matrix.
    decisions = mr.solve_many(task, precision="double")
    m = w.cdouble().movedim(-1, 0)
    x = torch.linalg.solve(
        m.mH @ m + torch.eye(3), m.mH @ data.cdouble().permute(2, 1, 0)
    )
    torch.testing.assert_close(
        torch.stack([d.x for d in decisions]),
        x.permute(2, 1, 0).cfloat(),
        rtol=3e-5,
        atol=1e-7,
    )
    assert all("shared Mix" in d.result.reason for d in decisions)
    _, single, y = problem(sites=1)
    global_task = mr.LeastSquares(single, torch.stack([y, y]), 1.0)
    with pytest.raises(ValueError, match="independent local"):
        mr.solve_many(global_task, method="direct")
    assert all(d.result.method != "direct" for d in mr.solve_many(global_task, check=1))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("edit", ["compact", "expanded"])
def test_divergent_broadcast_refused(packed, edit):
    w, op, b = problem(shared=True)
    if not packed:
        op = mr.Mix(w.expand(3, 3, 5), op.ishape)
    task = mr.LeastSquares(op, torch.stack([b, 2 * b]), 1.0)
    full = op.weights
    assert all(r.result.converged for r in mr.solve_many(task))
    if edit == "expanded":
        # A real edit evades the check for an imaginary diagonal.
        full.flatten()[0] += 1
        with pytest.raises(ValueError, match="broadcast Mix"):
            mr.solve_many(task)
        with pytest.raises(ValueError, match="broadcast Mix"):
            mr.solve(mr.LeastSquares(op, b, 1.0))
    else:
        # A normal source edit renews the operator and its expanded copy.
        # It must continue to work and use the new equation.
        before = op(b).clone()
        op._spread.compact[0].add_(1)
        out = mr.solve_many(task)
        assert not torch.equal(before, op(b))
        for d, y in zip(out, task.data, strict=True):
            residual = op.H(op(d.x) - y) + d.x
            assert residual.norm() <= 1e-5 * op.H(y).norm()
