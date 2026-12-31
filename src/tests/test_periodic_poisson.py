"""Singular periodic equations and rank-deficient gradient fits."""

from dataclasses import replace

import mrlang as mr
import pytest
import torch


def _matrix(g, dtype):
    # Dense incidence matrix by explicit periodic neighbour indices.
    n = torch.tensor(g.ishape).prod().item()
    points = torch.arange(n).reshape(g.ishape)
    identity = torch.eye(n, dtype=dtype)
    rows = []
    for axis, scale in zip(g.axes, g.scales, strict=True):
        permutation = (torch.arange(g.ishape[axis]) + 1) % g.ishape[axis]
        neighbours = points.index_select(axis, permutation).flatten()
        rows.append(scale * (identity[neighbours] - identity))
    return torch.cat(rows)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("method", ["auto", "direct"])
def test_periodic_gauges(dtype, method):
    g = mr.Gradient((3, 2, 4), axes=(0, 2, 2), scales=(-0.5, 1, 0.25))
    gen = torch.Generator().manual_seed(918)
    b = torch.randint(-6, 6, (3, 2, 4), generator=gen).to(dtype)
    if b.is_complex():
        b.imag = torch.randint(-6, 6, b.shape, generator=gen)
    b -= torch.roll(b, 1, 0)
    problem = mr.PeriodicPoisson(g, b, gauge="minimum_norm")
    decision = mr.solve(problem, method=method)
    r = decision.result
    assert r.method == "direct" and decision.precision == "double" and r.converged
    assert r.axes == (0, 2) and r.nullity == 2 and r.compatibility_defect == 0
    assert r.normal_residual <= 1e-5 * r.initial_normal_residual
    d = _matrix(g, torch.complex128 if b.is_complex() else torch.float64)
    k = d.mH @ d
    expected = torch.linalg.pinv(k) @ b.to(d.dtype).flatten()
    torch.testing.assert_close(r.x.flatten(), expected.to(dtype))
    assert r.residual == pytest.approx(
        (k @ r.x.flatten().to(d.dtype) - b.flatten()).norm().item()
    )
    zero = mr.solve(replace(problem, gauge="mean_zero"))
    torch.testing.assert_close(zero.x, r.x)

    means = torch.tensor([1, -2], dtype=dtype)
    if b.is_complex():
        means *= 1 + 0.5j
    other = mr.solve(replace(problem, gauge="mean", mean=means))
    torch.testing.assert_close(other.x, r.x + means[None, :, None])
    torch.testing.assert_close(other.x.mean((0, 2)), means)
    assert other.x.norm() > r.x.norm()
    assert other.result.gauge_defect < 1e-6


def test_rank_deficient_fit():
    # The zero scale leaves one independent constant per row. The first
    # channel has no fit at all. The other data are not an exact gradient.
    g = mr.Gradient((3, 5), scales=(0.0, 1.75))
    y = torch.randn(
        g.oshape, generator=torch.Generator().manual_seed(290), dtype=torch.complex64
    )
    p = mr.PeriodicPoisson(g, y, formulation="least_squares", gauge="minimum_norm")
    r = mr.solve(p).result
    d = _matrix(g, torch.complex128)
    expected = torch.linalg.pinv(d) @ y.cdouble().flatten()
    torch.testing.assert_close(r.x, expected.reshape(g.ishape).cfloat())
    assert r.nullity == 3 and r.axes == (1,)
    residual = d @ r.x.flatten().cdouble() - y.flatten()
    assert r.residual == pytest.approx(float(residual.norm()))
    assert r.residual > 1
    assert r.normal_residual == pytest.approx(float((d.mH @ residual).norm()))
    assert r.normal_residual < 1e-5 * r.initial_normal_residual


def test_incompatible_even_when_global_mean_is_zero(monkeypatch):
    g = mr.Gradient((3, 4), axes=1)
    b = torch.tensor(
        [[1.0, -1.0, 2.0, -2.0], [1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]
    )
    assert b.sum() == 0
    problem = mr.PeriodicPoisson(g, b, gauge="mean_zero")

    def no_fft(*args, **kwargs):
        pytest.fail("incompatible RHS reached FFT")

    monkeypatch.setattr(torch.fft, "fftn", no_fft)
    with pytest.raises(ValueError, match="incompatible.*constant defect"):
        mr.solve(problem)


def test_user_compatibility_and_original_residual():
    g = mr.Gradient((4,))
    b = torch.tensor([1.0, -1.0, 0.0, 1e-6])
    p = mr.PeriodicPoisson(g, b, gauge="mean_zero")
    with pytest.raises(ValueError, match="incompatible"):
        mr.solve(p)
    p = replace(p, compatibility_rtol=1e-5)
    result = mr.solve(p).result
    assert result.compatibility_defect == pytest.approx(5e-7)
    assert result.residual >= result.compatibility_defect
    with pytest.raises(FloatingPointError, match="original residual"):
        mr.solve(p, accuracy=1e-8)
    # A huge allowed mean obliterates a small correction on cast to float32.
    with pytest.raises(FloatingPointError, match="original residual"):
        mr.solve(replace(p, gauge="mean", mean=1e8))


def test_all_null_and_locks():
    g = mr.Gradient((3, 1), axes=(0, 1), scales=(0, 1))
    p = mr.PeriodicPoisson(g, torch.zeros(g.ishape), gauge="mean", mean=2)
    d = mr.solve(p, method="direct", precision="double")
    assert d.result.nullity == 3 and d.result.axes == ()
    assert d.result.residual == 0
    torch.testing.assert_close(d.x, torch.full(g.ishape, 2.0))
    with pytest.raises(ValueError, match="incompatible"):
        mr.solve(replace(p, data=p.data + 1))
    for options in (
        dict(method="cg"),
        dict(method="lsmr"),
        dict(method="lsqr"),
        dict(precision="single"),
        dict(precond="auto"),
        dict(implicit=True),
    ):
        with pytest.raises(ValueError, match="direct"):
            mr.solve(p, **options)
    with mr.memory(budget=d.peak_planned_bytes - 1):
        with pytest.raises(MemoryError):
            mr.solve(p, memory="1MiB")
    mr.solve(p, memory=d.peak_planned_bytes)


def test_bad_problems():
    g = mr.Gradient((3, 4))
    p = mr.PeriodicPoisson(g, torch.zeros(g.ishape), gauge="mean_zero")
    with pytest.raises(TypeError, match="gauge"):
        mr.PeriodicPoisson(g, p.data)
    with pytest.raises(TypeError, match="Gradient"):
        mr.solve(replace(p, gradient=mr.Identity(g.ishape)))
    for changes in (
        dict(gauge="unknown"),
        dict(mean=2),
        dict(gauge="mean"),
        dict(gauge="mean", mean=torch.ones(3)),
        dict(gauge="mean", mean=0.1j),
        dict(formulation="project"),
        dict(compatibility_rtol=1.0),
        dict(gradient=mr.Gradient(g.ishape, scales=[float("nan"), 1])),
        dict(data=p.data.clone().requires_grad_()),
        dict(data=p.data.double()),
        dict(data=p.data + torch.nan),
        dict(data=p.data.T),
    ):
        with pytest.raises(ValueError):
            mr.solve(replace(p, **changes))


def test_smooth_image_from_periodic_gradients():
    x, y = torch.meshgrid(torch.arange(96) / 96, torch.arange(128) / 128, indexing="ij")
    truth = (torch.sin(4 * torch.pi * x) + 1j * torch.cos(10 * torch.pi * y)) * (
        1 + 0.25 * torch.sin(16 * torch.pi * y)
    )
    g = mr.Gradient(truth.shape, scales=(0.7, 1.3))
    data = g(truth)
    p = mr.PeriodicPoisson(g, data, formulation="least_squares", gauge="minimum_norm")
    d = mr.solve(p)
    assert (d.x - truth).norm() < 1e-6 * truth.norm()
    assert g.H(g(d.x) - data).norm() < 1e-5 * g.H(data).norm()


def test_range_check_preserves_small_constant_under_cancellation():
    # A naive double sum can give zero despite a nonzero constant mode.
    b = torch.tensor([1e20, 1, -1e20], dtype=torch.complex64)
    g = mr.Gradient(b.shape)
    p = mr.PeriodicPoisson(g, b, gauge="mean_zero")
    with pytest.raises(ValueError, match="incompatible"):
        mr.solve(p)


@pytest.mark.parametrize("fit", [False, True])
def test_masked_components(fit):
    g = mr.Gradient((3, 3, 4), axes=(1, 2), scales=(1.25, -0.5))
    mask = torch.tensor([True, False, True])[:, None, None]
    active = mask.expand(g.ishape).flatten().repeat(len(g.axes))
    a = active[:, None] * _matrix(g, torch.complex128)
    gen = torch.Generator().manual_seed(259)
    if fit:
        data = torch.randn(g.oshape, generator=gen, dtype=torch.complex64)
        matrix = a
    else:
        matrix = a.mH @ a
        data = torch.randint(-6, 6, g.ishape, generator=gen).cfloat()
        data = mask * (data - data.roll(1, 1))
    p = mr.PeriodicPoisson(
        g,
        data,
        formulation="least_squares" if fit else "system",
        gauge="minimum_norm",
        mask=mask,
    )
    minimal = mr.solve(p)
    r = minimal.result
    assert r.unobserved == 12
    assert r.nullity == 14 == matrix.shape[1] - int(torch.linalg.matrix_rank(matrix))
    target = torch.linalg.pinv(matrix) @ data.flatten().cdouble()
    torch.testing.assert_close(minimal.x.flatten(), target.cfloat())
    means = torch.tensor([0.75j, -1 + 2j, 0.5], dtype=torch.complex64)
    chosen = mr.solve(replace(p, gauge="mean", mean=means))
    torch.testing.assert_close(chosen.x, minimal.x + means[:, None, None])
    torch.testing.assert_close(chosen.x[1], means[1].expand(3, 4))
    residual = matrix @ chosen.x.flatten().cdouble() - data.flatten()
    assert chosen.result.residual == pytest.approx(float(residual.norm()))
    if fit:
        assert chosen.result.residual >= data[:, 1].norm()
        normal = a.mH @ residual
        assert chosen.result.normal_residual == pytest.approx(float(normal.norm()))
    else:
        # Even with a zero slice mean this slice cannot have any source.
        data[1, 0, :2] = torch.tensor([1, -1])
        with pytest.raises(ValueError, match="incompatible.*unobserved"):
            mr.solve(p)
    partial = mask.expand(g.ishape).clone()
    partial[0, 0, 0] = False
    with pytest.raises(ValueError, match="whole periodic"):
        mr.solve(replace(p, mask=partial))
    with pytest.raises(TypeError, match="Boolean"):
        mr.solve(replace(p, mask=mask.float()))
    with pytest.raises(ValueError, match="broadcast"):
        mr.solve(replace(p, mask=torch.ones(5, dtype=torch.bool)))
