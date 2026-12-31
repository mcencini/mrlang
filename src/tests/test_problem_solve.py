"""One fixed MRI objective, multiple solver and workspace choices."""

import mrlang as mr
import pytest
import torch
from mrlang import _stream
from test_least_squares import problem as dense_problem
from test_least_squares_aliases import problem


def test_sense_shared_budget_and_original_equation(monkeypatch):
    a, b, maps, mask = problem(2, 0, True, offset=1)
    task = mr.LeastSquares(a, b, damp=1)
    full = mr.solve(task, memory="8GB")
    assert full.precision == "single" and full.tile == 12
    # 2 images, 2 coil arrays and 3 local panels of 576 bytes each.
    base = 2 * (b.nbytes + b[0].nbytes)
    cap = base + 3 * 576
    seen = []
    original = torch.linalg.cholesky_ex

    def trace(gram):
        seen.append((gram.shape[0], _stream.budget(b.device)))
        return original(gram)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", trace)
    with mr.memory(budget=cap):
        tiled = mr.solve(task, memory="1MiB")
        assert _stream.given_budget() == cap
    assert seen == [(3, 0)] * 4
    assert tiled.peak_planned_bytes == cap
    assert tiled.tile == 3 and not tiled.refusals
    assert mr.solve(task, memory=cap - 1).tile == 2
    assert mr.solve(task, memory=cap, precision="double").tile == 2
    small = mr.solve(task, memory=base + 575)
    assert small.result.method == "cg" and small.tile == 0
    assert small.precision is None and len(small.refusals) == 2
    assert small.peak_planned_bytes == 4 * b[0].nbytes + b.nbytes
    with pytest.raises(MemoryError, match="single direct"):
        mr.solve(task, method="direct", memory=base + 575)
    with pytest.raises(MemoryError, match="solver state"):
        mr.solve(task, memory=small.peak_planned_bytes - 1)

    n = maps[0].numel()
    eye = torch.eye(n, dtype=torch.complex128)
    axes = (-2, -1)
    basis = eye.view(n, 1, *a.ishape) * maps
    y = torch.fft.fftn(torch.fft.ifftshift(basis, dim=axes), dim=axes, norm="ortho")
    matrix = (mask * torch.fft.fftshift(y, dim=axes)).flatten(1).T
    rhs = matrix.mH @ b.cdouble().flatten()
    h = matrix.mH @ matrix + eye
    ref = torch.linalg.solve(h, rhs)
    for out in (full, tiled, small, mr.solve(task, optimize="memory")):
        x = out.x.flatten().cdouble()
        assert (h @ x - rhs).norm() <= 1e-5 * rhs.norm()
        torch.testing.assert_close(x, ref, rtol=3e-5, atol=1e-5)


def test_precision_retry_budget_and_updated_inputs():
    a, b, maps, mask = problem(2, 0, True, offset=1)
    task = mr.LeastSquares(a, b, damp=0.005)
    out = mr.solve(task)
    assert out.precision == "double" and "weak shift" in out.refusals[0]
    with pytest.raises(FloatingPointError, match="weak shift"):
        mr.solve(task, precision="single")
    base = 2 * (b.nbytes + b[0].nbytes)
    out = mr.solve(task, memory=base + 576)
    assert out.result.method == "cg" and len(out.refusals) == 2
    assert out.peak_planned_bytes == out.result.state_bytes
    maps.mul_(0.5)
    b.mul_(2)
    mask[1] = True
    again = mr.solve(task)
    assert again.result.method == "cg"
    with pytest.raises(ValueError, match="regular"):
        mr.solve(task, method="direct")
    fresh = (
        mr.Sampling(mask.clone(), maps.shape)
        @ mr.FFT(maps.shape, (1, 2), centred=True)
        @ mr.Coils(maps.clone(), a.ishape)
    )
    torch.testing.assert_close(again.x, mr.solve(mr.LeastSquares(fresh, b, 0.005)).x)


@pytest.mark.parametrize("cap,method", [(240, "lsmr"), (208, "lsqr"), (168, "cg")])
def test_iterative_policy_and_pins(cap, method):
    matrix, op, b = dense_problem(5, 4)
    task = mr.LeastSquares(op, b, 0.5)
    out = mr.solve(task, memory=cap)
    assert out.result.method == method and out.peak_planned_bytes == cap
    assert mr.solve(task, method=method).result.method == method
    assert mr.solve(task, optimize="memory").result.method == "cg"
    ref = torch.linalg.lstsq(
        torch.cat([matrix.cdouble(), 0.5 * torch.eye(4)]),
        torch.cat([b.cdouble(), torch.zeros(4)]),
    ).solution
    torch.testing.assert_close(out.x.cdouble(), ref, atol=1e-5, rtol=3e-5)
    with pytest.raises(MemoryError):
        mr.solve(task, method=method, memory=cap - 1)
    with pytest.raises(FloatingPointError, match="normal residual"):
        mr.solve(task, method=method, iters=1)


def test_guards():
    a, b, *_ = problem(2, 0, True)
    task = mr.LeastSquares(a, b, 1)
    for options in (
        dict(method="lsmr", precision="single"),
        dict(optimize="speed"),
        dict(accuracy=float("nan")),
        dict(precision="half"),
        dict(method="abc"),
    ):
        with pytest.raises(ValueError):
            mr.solve(task, **options)
    for bad in (True, -1, 0, "4mbb", "oops", "inf", 1.5):
        with pytest.raises(ValueError, match="memory"):
            mr.solve(task, memory=bad)
    with pytest.raises(ValueError, match="positive"):
        mr.solve(mr.LeastSquares(a, b, 0))
    with pytest.raises(ValueError, match="fixed"):
        mr.solve(mr.LeastSquares(a, b.requires_grad_(), 1))


def test_screen_skips_failed_product_and_zero_has_no_factor(monkeypatch):
    from mrlang import _least_squares as ls

    a, b, maps, _ = problem(2, 0, True, offset=1)
    task = mr.LeastSquares(a, b, 0.005)
    original = ls._normal_solve
    calls = []

    def trace(*args, **kwargs):
        calls.append(kwargs["single"])
        return original(*args, **kwargs)

    monkeypatch.setattr(ls, "_normal_solve", trace)
    out = mr.solve(task)
    assert calls == [False]
    assert "first map column" in out.refusals[0]

    # An uninformative first column cannot exempt the rest of the map.
    maps[:, 0, 0] = 0
    calls.clear()
    retry = mr.solve(task)
    assert calls == [True, False]
    assert retry.precision == "double" and "weak shift" in retry.refusals[0]
    zero = mr.solve(mr.LeastSquares(a, torch.zeros_like(b), 1))
    assert zero.precision is None and zero.tile == zero.peak_gram_bytes == 0
    assert torch.count_nonzero(zero.x) == 0
