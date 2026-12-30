"""One coefficient budget across the product that emits MLIR and generated passes."""

import gc
import subprocess
from pathlib import Path

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _runtime
from torch.multiprocessing.reductions import StorageWeakRef

pytestmark = pytest.mark.skipif(_runtime.cpu_lines() is None, reason="needs CPU lines")


def payload(plan):
    kept = _composed._arrays(plan.operator._held, "cpu")
    sizes = {w.untyped_storage().data_ptr(): w.untyped_storage().nbytes() for w in kept}
    assert sum(sizes.values()) == sum(w.retained_bytes for w in plan.weights)
    return sum(sizes.values())


def test_joint_budget_favors_larger_saving():
    maps = torch.full((4, 8, 8), 0.501, dtype=torch.complex64)
    diag = torch.full((8, 8), 1.002)
    op = mr.Coils(maps, (8, 8)) @ mr.Diagonal(diag)
    exact = mr.plan_precision(op)
    assert exact.error_bound == 0
    assert payload(exact) == maps.nbytes + diag.nbytes
    # Either conversion fits by itself. Together they would exceed the limit.
    chosen = mr.plan_precision(op, max_error=0.003)
    assert [w.storage for w in chosen.weights] == [torch.bfloat16, torch.float32]
    assert "exceeds" in chosen.weights[1].reason
    assert 0.002 < chosen.error_bound < 0.003
    assert payload(chosen) == chosen.retained_bytes == maps.nbytes // 2 + diag.nbytes
    wide = mr.plan_precision(op, max_error=0.005)
    assert 0.004 < wide.error_bound < 0.005
    assert payload(wide) == (maps.nbytes + diag.nbytes) // 2
    x = torch.ones(8, 8, dtype=torch.complex64)
    for plan in (exact, chosen, wide):
        error = (plan.operator(x).cdouble() - maps.cdouble() * diag).norm()
        assert error <= (plan.error_bound + 1e-6) * x.norm()
    with pytest.raises(MemoryError):
        mr.plan_precision(op, max_error=0.003, max_bytes=chosen.retained_bytes - 1)


def encoding():
    g = torch.Generator().manual_seed(254)
    w = torch.randn(4, 8, 8, generator=g, dtype=torch.complex64)
    w /= w.norm(dim=0)
    mask = (torch.arange(8) % 2).float()[:, None]
    return (
        mr.Sampling(mask, w.shape) @ mr.FFT(w.shape, axes=(1, 2)) @ mr.Coils(w, (8, 8)),
        w,
        mask,
    )


def test_normal_shares_physical_weights_and_owns_snapshot():
    a, maps, mask = encoding()
    source = StorageWeakRef(maps.untyped_storage())
    p = mr.plan_precision(a.N, max_error=0.02)
    assert p.weights[0].factors == (0, 5) and p.weights[0].pairs
    assert p.weights[1].factors == (2, 3) and p.weights[1].reason == "exact conversion"
    assert p.arithmetic == p.accumulation == torch.float32
    assert payload(p) == p.retained_bytes == (maps.nbytes + mask.nbytes) // 2
    assert p.error_bound > 2 * p.weights[0].rounding_norm
    x = torch.ones(8, 8, dtype=torch.complex64)
    image = p.operator(x)
    maps.zero_()
    mask.zero_()
    del a, maps, mask
    gc.collect()
    assert source.expired()
    assert torch.equal(image, p.operator(x))
    assert image.norm() > 0


def test_pass_workspace_counts_against_budget():
    a, _, _ = encoding()
    p = mr.plan_precision(a, max_error=0.02)
    total = payload(p) + p.workspace_bytes
    assert p.workspace_bytes == p.operator.work * 8
    assert (
        mr.plan_precision(a, max_error=0.02, max_bytes=total).retained_bytes
        == p.retained_bytes
    )
    with pytest.raises(MemoryError):
        mr.plan_precision(a, max_error=0.02, max_bytes=total - 1)


@pytest.mark.parametrize("adjoint", [False, True])
def test_matrix_and_diagonal_against_double(adjoint):
    g = torch.Generator().manual_seed(835)
    d = torch.randn(8, 8, generator=g, dtype=torch.complex64)
    m = torch.randn(4, 8, generator=g)
    op = mr.Mix(m, d.shape) @ mr.Diagonal(d)
    if adjoint:
        op = op.H
    p = mr.plan_precision(op, max_error=0.5)
    assert all(w.storage == torch.bfloat16 for w in p.weights)
    x = torch.randn(op.ishape, generator=g, dtype=torch.complex64)
    matrix = m.cdouble()
    ideal = (
        d.conj() * (matrix.mH @ x.cdouble()) if adjoint else matrix @ (d.cdouble() * x)
    )
    error = (p.operator(x).cdouble() - ideal).norm()
    assert error <= (p.error_bound + 1e-6) * x.norm()
    ir, args = p.mlir()
    assert "pairs" in ir and "bf16" in ir and "complex<f32>" in ir
    assert sum(t.nbytes for t in args if isinstance(t, torch.Tensor)) == payload(p)


def test_selected_form_lowers_with_original_arithmetic():
    driver = Path(__file__).resolve().parents[2] / "build/compiler/mrlang-opt"
    if not driver.exists():
        pytest.skip("needs compiler build")
    a, _, _ = encoding()
    ir, _ = mr.plan_precision(a.N, max_error=0.02).mlir()
    result = subprocess.run(
        [driver, "--mri-lower-to-linalg"],
        input=ir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "arith.shli" in result.stdout
    assert "arith.mulf" in result.stdout and "complex<f32>" in result.stdout


def test_backend_rejection_retries_full(monkeypatch):
    compose = _composed.composed

    def full_only(op, device):
        return "missing pair reader" if op.pairs else compose(op, device)

    monkeypatch.setattr(_composed, "composed", full_only)
    p = mr.plan_precision(mr.Diagonal(torch.ones(8, 8, dtype=torch.complex64)))
    assert p.refusals == ("missing pair reader",)
    assert p.weights[0].storage == torch.complex64
    monkeypatch.setattr(_composed, "composed", lambda *args: "missing kernel")
    with pytest.raises(RuntimeError, match="missing kernel"):
        mr.plan_precision(mr.Diagonal(torch.ones(8, 8)))


def test_format_constraints():
    z = torch.ones(8, 8, dtype=torch.complex64)
    pinned = mr.plan_precision(mr.Diagonal(z, storage=torch.complex64), max_error=1)
    assert pinned.weights[0].storage == torch.complex64
    matrix = mr.plan_precision(mr.Mix(z, (8, 8)), max_error=1)
    assert matrix.weights[0].storage == torch.complex64
    largest = torch.full((8, 8), torch.finfo(torch.float32).max)
    wide = mr.plan_precision(mr.Diagonal(largest), max_error=1)
    assert "overflow" in wide.weights[0].reason
    with pytest.raises(ValueError, match="finite"):
        mr.plan_precision(mr.Diagonal(largest.fill_(torch.nan)))
    with pytest.raises(ValueError, match="fixed"):
        mr.plan_precision(mr.Diagonal(z.requires_grad_()))
    with pytest.raises(ValueError, match="unsupported"):
        mr.plan_precision(mr.Gradient(z.shape))
    for arg in (-1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_error"):
            mr.plan_precision(pinned.operator, max_error=arg)
        with pytest.raises(ValueError, match="max_bytes"):
            mr.plan_precision(pinned.operator, max_bytes=arg)


def test_odd_fft_phase_bytes_and_lazy_export():
    op = mr.FFT((5, 7), axes=(0, 1))
    size = 2 * 5 * 7 * 8
    p = mr.plan_precision(op)
    assert p.retained_bytes == size
    with pytest.raises(MemoryError):
        mr.plan_precision(op, max_bytes=size + p.workspace_bytes - 1)
    _, args = p.mlir()
    assert len(args) == 2
    assert all(not isinstance(t, torch.Tensor) for t in args)


def test_export_does_not_retain_expanded_weight():
    op = mr.Diagonal(torch.ones(4, 1), (4, 6))
    p = mr.plan_precision(op, max_bytes=8)
    assert p.retained_bytes == 8
    _, args = p.mlir()
    assert args[0].compact.nbytes == 8 and args[0]._full is None
    assert args[0].make().nbytes == 48
    assert args[0]._full is None
    x = torch.ones(4, 6, dtype=torch.complex64)
    assert torch.equal(p.operator(x), x)


def test_shared_normal_bound_by_dense_singular_values():
    g = torch.Generator().manual_seed(835)
    d = torch.randn(4, 6, generator=g, dtype=torch.complex64)
    m = torch.randn(2, 4, generator=g)
    op = (mr.Mix(m, d.shape) @ mr.Diagonal(d)).N
    p = mr.plan_precision(op, max_error=1)
    assert len(p.weights) == 2 and all(w.storage == torch.bfloat16 for w in p.weights)

    def normal(diag, matrix):
        a = torch.kron(matrix.cdouble(), torch.eye(6)) * diag.cdouble().flatten()
        return a.mH @ a

    exact = normal(d, m)
    rounded = normal(
        torch.view_as_complex(torch.view_as_real(d).bfloat16().float()),
        m.bfloat16().float(),
    )
    assert 0 < torch.linalg.matrix_norm(exact - rounded, ord=2) <= p.error_bound
    x = torch.randn(d.shape, generator=g, dtype=torch.complex64)
    torch.testing.assert_close(
        p.operator(x).flatten().cdouble(),
        rounded @ x.cdouble().flatten(),
        rtol=2e-5,
        atol=2e-6,
    )
