"""One coefficient budget across the product that emits MLIR and generated passes."""

import gc
import os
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


def check_lowering(ir, *, bf16=True):
    local = Path(__file__).resolve().parents[2] / "build/compiler/mrlang-opt"
    driver = os.environ.get("MRLANG_OPT", local)
    if not Path(driver).exists():
        pytest.skip("needs compiler build")
    result = subprocess.run(
        [driver, "--mri-lower-to-linalg"],
        input=ir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert ("arith.shli" in result.stdout) == bf16
    assert "arith.mulf" in result.stdout and "complex<f32>" in result.stdout


def test_selected_form_lowers_with_original_arithmetic():
    a, _, _ = encoding()
    check_lowering(mr.plan_precision(a.N, max_error=0.02).mlir()[0])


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


def blocks(w, packed):
    # Independently unpack three-by-three Hermitian matrices in column order.
    if not packed:
        return w.movedim(-1, 0).cdouble()
    a, b, c, d, e, f = w.cdouble()
    return torch.stack(
        [a, b, d, b.conj(), c, e, d.conj(), e.conj(), f], dim=-1
    ).reshape(-1, 3, 3)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("complex_weights", [False, True])
@pytest.mark.parametrize("adjoint", [False, True])
def test_sample_blocks(packed, complex_weights, adjoint):
    g = torch.Generator().manual_seed(837)
    shape = (6, 5) if packed else (2, 3, 5)
    w = torch.randn(shape, generator=g)
    if complex_weights:
        imag = torch.randn(shape, generator=g)
        if packed:
            imag[[0, 2, 5]] = 0
        w = torch.complex(w, imag)
    op = mr.Mix(w, (2, 3, 4, 5), axis=1, packed=packed)
    if adjoint:
        op = op.H
    p = mr.plan_precision(op, max_error=1)
    exact = blocks(w, packed)
    stored = w if complex_weights else w.bfloat16()
    rounded = blocks(stored, packed)
    assert payload(p) == p.retained_bytes == stored.nbytes
    assert p.weights[0].storage == stored.dtype and not p.weights[0].pairs
    assert p.error_bound == pytest.approx(
        (rounded - exact).norm(dim=(1, 2)).max().item()
    )
    difference = torch.block_diag(*(rounded - exact))
    assert torch.linalg.matrix_norm(difference, ord=2) <= p.error_bound + 1e-14
    x = torch.randn(op.ishape, generator=g, dtype=torch.complex64)
    want = torch.einsum(
        "sij,bjks->biks", rounded.mH if adjoint else rounded, x.cdouble()
    )
    w.zero_()
    torch.testing.assert_close(p.operator(x).cdouble(), want, atol=2e-6, rtol=2e-5)
    if complex_weights:
        assert "no complex BF16" in p.weights[0].reason


def test_packed_normal_multiplicity_and_cap():
    # The upper triangle alone underestimates the norm of this rank-one block.
    w = torch.full((6, 7), 1.001)
    normal = mr.Mix(w, (3, 7), packed=True).N
    p = mr.plan_precision(normal, max_error=0.02)
    delta = 3 * (float(w[0, 0]) - 1)
    assert p.weights[0].rounding_norm == pytest.approx(delta)
    assert p.weights[0].factors == (0, 1)
    assert payload(p) == w.nbytes // 2
    assert p.error_bound == pytest.approx((6 + 3 * delta) * delta)
    cap = p.retained_bytes + p.workspace_bytes
    with pytest.raises(MemoryError):
        mr.plan_precision(normal, max_error=1, max_bytes=cap - 1)
    full = mr.plan_precision(normal, max_error=0.017)
    assert full.error_bound == 0 and payload(full) == w.nbytes
    x = torch.ones(3, 7, dtype=torch.complex64)
    assert torch.equal(p.operator(x), 9 * x)


@pytest.mark.parametrize("packed", [False, True])
def test_matrix_broadcast_accounting(packed):
    lead = (6,) if packed else (2, 3)
    for trail, size in [((1, 5), 5), ((4, 1), 20)]:
        w = torch.ones(*lead, *trail).expand(*lead, 4, 5)
        p = mr.plan_precision(mr.Mix(w, (3, 4, 5), packed=packed))
        assert payload(p) == p.retained_bytes == size * 6 * 2
        assert p.mlir()[1][0].nbytes == p.retained_bytes
        x = torch.ones(3, 4, 5, dtype=torch.complex64)
        assert torch.all(p.operator(x) == 3)


def test_matrix_group_distinguishes_storage_layout():
    w = torch.arange(6.0).reshape(3, 2)
    op = mr.Mix(w, (2, 2)) @ mr.Mix(w, (2, 2), packed=True)
    p = mr.plan_precision(op)
    assert len(p.weights) == 2 and payload(p) == w.nbytes
    x = torch.ones(2, 2, dtype=torch.complex64)
    torch.testing.assert_close(p.operator(x), w.cfloat() @ (w[:2] + w[1:]).cfloat())


@pytest.mark.parametrize("adjoint", [False, True])
def test_projected_matrix(adjoint):
    w = torch.randn(4, 3, 7)
    op = mr.Mix(w, (3, 7)) @ mr.RealPart((3, 7), 3)
    if adjoint:
        op = op.H
    p = mr.plan_precision(op, max_error=1)
    x = torch.randn(op.ishape, dtype=torch.complex64)
    m = w.bfloat16().float()
    if adjoint:
        m = m.transpose(0, 1)
    want = torch.einsum("ijs,js->is", m, x.real)
    torch.testing.assert_close(p.operator(x), want.cfloat())
    assert payload(p) == w.nbytes // 2


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_block_mlir(packed, dtype):
    w = torch.ones((6, 5) if packed else (2, 3, 5), dtype=dtype)
    op = mr.Mix(w, (3, 5), packed=packed) @ mr.RealPart((3, 5), 3)
    ir, _ = mr.plan_precision(op).mlir()
    assert "mri.real_part" in ir and ("packed" in ir) == packed
    check_lowering(ir, bf16=dtype == torch.float32)


def test_reject_ambiguous_matrix_contracts():
    with pytest.raises(ValueError, match="real diagonal"):
        mr.plan_precision(mr.Mix(torch.full((6,), 1j), (3, 5), packed=True))
    with pytest.raises(ValueError, match="direct matrix"):
        mr.plan_precision(
            mr.Mix(
                torch.ones(6, 1),
                (3, 5),
                packed=True,
                places=torch.zeros(5, dtype=torch.int32),
            )
        )
    with pytest.raises(ValueError, match="unsupported"):
        mr.plan_precision(mr.RealPart((3, 5), 3, torch.ones(5)))


def test_partial_projection_preserves_complex_tail():
    x = torch.randn(3, 4, 6, 7, dtype=torch.complex64)
    p = mr.plan_precision(mr.RealPart(x.shape, 2))
    y = p.operator(x)
    assert torch.equal(y[:2], x[:2].real.cfloat())
    assert torch.equal(y[2], x[2])
    assert not p.weights and p.retained_bytes == p.error_bound == 0


def test_coil_plan_binds_measured_bf16_snapshot(monkeypatch):
    from mrlang import _operator_precision as precision

    a, _, _ = encoding()
    measured = []
    original = precision.as_given

    def observe(op):
        w = original(op)
        if isinstance(op, mr.Coils) and op.pairs:
            measured.append((w.data_ptr(), StorageWeakRef(w.untyped_storage())))
        return w

    monkeypatch.setattr(precision, "as_given", observe)
    plan = mr.plan_precision(a.N, max_error=0.02)
    assert plan.weights[0].factors == (0, 5)
    assert len(measured) == 1
    assert measured[0][0] in {
        w.data_ptr() for w in _composed._arrays(plan.operator._held, "cpu")
    }
    # An unselected candidate must not remain in the full plan.
    full = mr.plan_precision(a.N)
    assert not full.weights[0].pairs and len(measured) == 2
    gc.collect()
    assert measured[1][1].expired() and not measured[0][1].expired()


@pytest.mark.parametrize("scale", [1e-30, 1e23])
def test_broadcast_column_norm_uses_double_squares(scale):
    # Squaring these component errors in FP32 would underflow or overflow.
    w = torch.full((2, 3, 1, 4), (0.731 + 0.613j) * scale, dtype=torch.complex64)
    op = mr.Multiply(w, ishape=(5, 4))
    codes = torch.view_as_real(w).bfloat16()
    delta = w.cdouble() - torch.view_as_complex(codes.float())
    exact = float(delta.expand(op.oshape).norm(dim=(0, 1)).max())
    p = mr.plan_precision(op, max_error=1.01 * exact)
    assert p.weights[0].pairs
    assert p.error_bound == pytest.approx(exact, rel=1e-13, abs=0)
    assert mr.plan_precision(op, max_error=0.99 * exact).error_bound == 0


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_component_cannot_hide_in_norm(bad):
    w = torch.ones(3, 5, 4, dtype=torch.complex64)
    w[1, 2, 3] = complex(0, bad)
    with pytest.raises(ValueError, match="finite"):
        mr.plan_precision(mr.Coils(w, (5, 4)), max_error=1)


def test_broadcast_leading_axis_keeps_each_output():
    w = torch.full((1, 3, 5), 1.001 + 0.1j, dtype=torch.complex64)
    op = mr.Coils(w.expand(4, 3, 5), (3, 5))
    # Bind an expanded view, avoiding the constructor's contiguous copy.
    op.weights = w.expand(4, 3, 5)
    plan = mr.plan_precision(op, max_error=0.1)
    rounded = torch.view_as_complex(torch.view_as_real(w).bfloat16().float())
    expected = 2 * float((w.cdouble() - rounded).abs().max())
    assert plan.error_bound == pytest.approx(expected, rel=1e-13)
    x = torch.ones(op.ishape, dtype=torch.complex64)
    assert torch.equal(plan.operator(x), rounded.expand(op.oshape))


@pytest.mark.parametrize("shape", [(3, 5471), (5, 77, 47), (4, 11, 13, 31)])
def test_coil_norm_in_partial_final_tile(shape):
    # The largest column and its entire perturbation lie in the final tile.
    w = torch.full(shape, 0.25 + 0.25j, dtype=torch.complex64)
    w.flatten(1)[:, -1] = 1.003 + 0.731j
    op = mr.Coils(w, shape[1:])
    rounded = torch.view_as_complex(torch.view_as_real(w).bfloat16().float())
    expected = float((w.cdouble() - rounded).norm(dim=0).max())
    plan = mr.plan_precision(op, max_error=expected * 1.01)
    assert plan.error_bound == pytest.approx(expected, rel=1e-13)
    assert plan.weights[0].pairs and plan.retained_bytes == w.nbytes // 2
    x = torch.ones(op.ishape, dtype=torch.complex64)
    assert torch.equal(plan.operator(x), rounded)
    assert mr.plan_precision(op, max_error=expected * 0.99).error_bound == 0


def test_coil_overflow_does_not_skip_nonfinite_later_tile():
    w = torch.ones(4, 129, 128, dtype=torch.complex64)
    w[0, 0, 0] = torch.finfo(torch.float32).max
    op = mr.Coils(w, w.shape[1:])
    plan = mr.plan_precision(op, max_error=1)
    assert plan.weights[0].reason == "BF16 overflow"
    assert plan.retained_bytes == w.nbytes
    w[-1, -1, -1] = complex(0, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        mr.plan_precision(op, max_error=1)
    w[0, 0, 0] = 1
    w[-1, -1, -1] = torch.finfo(torch.float32).max
    assert mr.plan_precision(op, max_error=1).weights[0].reason == "BF16 overflow"


@pytest.mark.parametrize("shape", [(0, 5, 7), (2, 0, 5)])
def test_empty_coil_axis_or_image_rejected(shape):
    op = mr.Coils(torch.empty(shape, dtype=torch.complex64), shape[1:])
    with pytest.raises(ValueError, match="nonempty"):
        mr.plan_precision(op)


def test_expected_uses_skips_unneeded_conversion(monkeypatch):
    from mrlang import _operator_precision as precision

    op = mr.Diagonal(torch.full((5, 6), 1.001))
    for value in (0, -1, 0.1, True):
        with pytest.raises(ValueError, match="expected_uses"):
            mr.plan_precision(op, expected_uses=value)
    default = mr.plan_precision(op, max_error=0.1)
    assert default.estimated_coefficient_traffic is None
    assert default.weights[0].storage == torch.bfloat16
    make = precision._Group.make

    def full_only(group, narrow):
        assert not narrow
        return make(group, narrow)

    monkeypatch.setattr(precision._Group, "make", full_only)
    p = mr.plan_precision(op, max_error=0.1, expected_uses=1)
    assert p.weights[0].storage == torch.float32 and p.error_bound == 0
    assert p.estimated_coefficient_traffic == 3 * op.weights.nbytes


def test_expected_uses_retries_after_rejection(monkeypatch):
    compose = _composed.composed

    def pairs_only(op, device):
        return compose(op, device) if op.pairs else "missing wide reader"

    monkeypatch.setattr(_composed, "composed", pairs_only)
    op = mr.Diagonal(torch.ones(8, 8, dtype=torch.complex64))
    p = mr.plan_precision(op, expected_uses=1)
    assert p.refusals == ("missing wide reader",)
    assert p.weights[0].pairs and p.error_bound == 0


@pytest.mark.parametrize("uses", [1, 7, 24])
def test_expected_uses_matches_exhaustive_weighted_normal(uses):
    # A shared basis appears twice, a voxelwise diagonal once. Enumerate
    # all four storage options independently of the planner and its heap.
    m = torch.full((4, 3), 0.501)
    d = torch.full((4, 8), 0.751)
    basis = mr.Mix(m, (3, 8))
    op = basis.H @ mr.Diagonal(d) @ basis
    a, b = float(m.double().norm()), float(d.double().abs().max())
    da = float((m.double() - m.bfloat16()).norm())
    db = float((d.double() - d.bfloat16()).abs().max())
    options = []
    for matrix in (False, True):
        for diagonal in (False, True):
            error = (a + matrix * da) ** 2 * (b + diagonal * db) - a**2 * b
            size = (24 if matrix else 48) + (64 if diagonal else 128)
            setup = (8 if matrix else 2) * 48 + (8 if diagonal else 2) * 128
            reads = uses * ((48 if matrix else 96) + (64 if diagonal else 128))
            options.append((setup + reads, error, size, (matrix, diagonal)))
    for cap in (88, 112, 152, 176):
        for limit in (0, 0.005, 0.01, 0.02):
            eligible = [o for o in options if o[1] <= limit and o[2] <= cap]
            if not eligible:
                with pytest.raises(MemoryError):
                    mr.plan_precision(
                        op, expected_uses=uses, max_bytes=cap, max_error=limit
                    )
                continue
            cost, error, size, flags = min(eligible)
            p = mr.plan_precision(
                op, expected_uses=uses, max_bytes=cap, max_error=limit
            )
            assert p.weights[0].factors == (0, 2)
            assert tuple(w.storage == torch.bfloat16 for w in p.weights) == flags
            assert p.retained_bytes == size and p.workspace_bytes == 0
            assert p.estimated_coefficient_traffic == cost
            assert p.error_bound == pytest.approx(error, abs=1e-14)


def test_expected_uses_multiecho_matrix_against_double():
    model = mr.MultiEcho(torch.linspace(0.005, 0.04, 8), (9, 7))
    x = model.initial(R2=25, field=4, water=1 + 0.3j)
    matrix, projection = model.linearize(x)._factors()
    w = matrix.weights
    stacked = torch.cat((w.real, w.imag))
    op = mr.Mix(stacked, x.shape)
    g = torch.Generator().manual_seed(848)
    v = torch.randn(x.shape, dtype=torch.complex64, generator=g)
    v[: projection.count].imag.zero_()
    ref = torch.einsum("ijhw,jhw->ihw", stacked.cdouble(), v.cdouble())
    for uses, dtype in ((1, torch.float32), (24, torch.bfloat16)):
        p = mr.plan_precision(op, expected_uses=uses, max_error=0.01)
        assert p.weights[0].storage == dtype
        assert p.error_bound <= 0.01
        assert (p.operator(v) - ref).norm() <= (p.error_bound + 1e-6) * v.norm()


def test_deferred_overflow_keeps_coefficient_cap():
    from mrlang import _operator_precision as precision

    weights = (
        torch.ones(1, dtype=torch.float32),
        torch.full((1,), torch.finfo(torch.float32).max, dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
    )
    assert weights[1].bfloat16().isinf().all()
    groups = [precision._group(mr.Diagonal(w), w, i) for i, w in enumerate(weights)]
    for group in groups:
        precision._prepare(group, False)
    # With one expected use, all conversions are deferred. Discovering
    # that the middle coefficient cannot narrow must not let a queued
    # full-size choice skip its original extra bytes before binding.
    assert list(precision._choices(groups, 0.0, 8, 1)) == [((True, False, True), 0.0)]


def test_rounding_majorant_recovers_after_intermediate_underflow():
    from fractions import Fraction

    from mrlang import _operator_precision as precision

    small = torch.full((1,), 1e-38, dtype=torch.float32)
    large = torch.full((1,), 1e38, dtype=torch.float32)
    groups = [
        precision._group(mr.Diagonal(w), w, i)
        for i, w in enumerate((small, large))
    ]
    for i, group in enumerate(groups):
        group.positions = list(range(9 * i, 9 * (i + 1)))
    precision._prepare(groups[0], True)
    precision._prepare(groups[1], False)

    # The exact scalar product majorant uses the measured FP32/BF16
    # coefficients, not the floating-point order of their application.
    a = Fraction(float(small.item()))
    q = Fraction(float(small.bfloat16().item()))
    b = Fraction(float(large.item()))
    expected = ((a + abs(q - a)) ** 9 - a**9) * b**9
    assert expected > Fraction(1, 1000)
    found = precision._bound(groups, (True, False))
    assert Fraction(found) >= expected
    assert found < 0.01
    assert precision._bound(groups, (True,)) == found
    assert precision._bound(groups, (False, False)) == 0
    assert precision._bound(groups[:1], (True,)) > 0
    # The old zero bound let this assignment into the candidate search.
    choices = list(precision._choices(groups, 0.001, 8, 1))
    assert ((False, False), 0.0) in choices
    assert all(not flags[0] for flags, _ in choices)
