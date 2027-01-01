"""Dense real-parameter references for finite and stationary echo pipelines."""

import cmath

import pytest
import torch
from mrlang import _runtime

from bench.phase_response import KINDS, SHIFT, Scan, finite_calls, rel, validate


def matrix(scan, compact):
    n = scan.n
    a = torch.arange(n) - n // 2
    grid = torch.cartesian_prod(a, a).flip(-1).double() / n
    f = scan.k.flatten(1, 2).double() @ grid.T
    f = torch.exp(-2j * torch.pi * f) / n
    w = scan.maps
    if compact:
        w = torch.view_as_complex(torch.view_as_real(w).bfloat16().float())
    phase = (
        torch.ones_like(scan.water).expand(3, n, n)
        if scan.phase is None
        else scan.phase
    )
    return (
        torch.einsum(
            "ft,jf,cv,ftv,jv->cftjv",
            scan.weights.flatten(1).cdouble(),
            scan.basis.cdouble(),
            w.flatten(1).cdouble(),
            f,
            phase.flatten(1).cdouble(),
        )
        .flatten(0, 2)
        .flatten(1)
    )


def reference(scan, compact, finite):
    a = matrix(scan, False)
    b = matrix(scan, compact)
    q = b.H @ b + SHIFT * torch.eye(b.shape[1], dtype=b.dtype)
    t = scan.times.double()
    design = torch.stack((torch.ones_like(t), -t), dim=1)
    fit = torch.linalg.pinv(design)

    def forward(z):
        rate = scan.rate.double() + 4 * z[0]
        field = scan.field.double() + z[1]
        images = scan.water.cdouble() * torch.exp(
            t[:, None, None] * (2j * torch.pi * field - rate)
        )
        rhs = b.H @ (a @ images.flatten() + scan.noise.cdouble().flatten())
        if finite:
            krylov = torch.stack((rhs, q @ rhs), dim=1)
            x = krylov @ torch.linalg.solve(krylov.H @ q @ krylov, krylov.H @ rhs)
        else:
            x = torch.linalg.solve(q, rhs)
        x = x.view(3, -1)
        rate = (fit @ x.abs().log())[1]
        field = (x[-1] / x[0]).angle() / (2 * torch.pi * (t[-1] - t[0]))
        return x, ((rate / 25) ** 2 + (field / 8) ** 2).mean()

    return forward


def check_reference(scan, compact, acquire, op, mode, candidate):
    forward = reference(scan, compact, mode == 2)
    point = torch.zeros(2, dtype=torch.double)
    expected, _ = forward(point)
    grad = torch.autograd.functional.jacobian(lambda z: forward(z)[1], point)
    H = torch.autograd.functional.hessian(lambda z: forward(z)[1], point)
    result = [v.cpu() for v in candidate.products(acquire, op, mode)]
    assert rel(result[0].flatten().cdouble(), expected.flatten()) < 2e-5
    assert rel(result[-2].double(), grad) < 2e-4
    assert rel(result[-1].double(), H) < 3e-4
    assert rel(result[-1], result[-1].T) < 3e-5
    # Central differences of both independent gradient components.
    direction = torch.tensor([1.0, -0.7], dtype=point.dtype)

    def g(h):
        return torch.autograd.functional.jacobian(
            lambda z: forward(z)[1], point + h * direction
        )

    errors = [
        rel((g(h) - g(-h)) / (2 * h), H @ direction) for h in (0.2, 0.1, 0.05, 0.025)
    ]
    assert all(b < 0.31 * a for a, b in zip(errors, errors[1:], strict=False))
    assert errors[-1] < 2e-5
    return result


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    return request.param


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("compact", [False, True])
def test_phase_response(kind, compact, device):
    if device == "cpu" and (
        _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None
    ):
        pytest.skip("needs CPU lines and solver libraries")
    scan = Scan(5, kind, 30, seed=173294)
    candidate = Scan(5, kind, 30, seed=173294, device=device)
    acquire, op = candidate.op(False), candidate.op(compact)
    candidate.calibrate(acquire)
    scan.noise = candidate.noise.detach().cpu()
    a = matrix(scan, compact)
    # An independent random complex cotangent probes the actual adjoint.
    rng = torch.Generator().manual_seed(173295)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=rng)
    y = torch.randn(op.oshape, dtype=torch.complex64, generator=rng)
    assert (
        rel(op(x.to(device)).cpu().flatten().cdouble(), a @ x.flatten().cdouble())
        < 6e-6
    )
    assert (
        rel(op.H(y.to(device)).cpu().flatten().cdouble(), a.H @ y.flatten().cdouble())
        < 6e-6
    )
    check_reference(scan, compact, acquire, op, 2, candidate)
    result = check_reference(scan, compact, acquire, op, "implicit", candidate)
    certify_solution(scan, acquire, op, a, result[0], x, candidate)
    finite = [v.cpu() for v in candidate.products(acquire, op, 14)]
    replay = candidate.products(acquire, op, 14, checkpoint_every=4)
    for got, want in zip(replay, finite, strict=True):
        torch.testing.assert_close(got.cpu(), want, atol=3e-5, rtol=3e-4)
    assert validate(finite, result)["hessian_rel"] < 1e-4
    assert rel(result[1], op.N(result[0].to(device)).cpu() + SHIFT * result[0]) < 2e-6


def test_refuse_branch_and_magnitude(device):
    scan = Scan(5, "cartesian", 30, device=device)
    echo = torch.ones(3, 5, 5, dtype=torch.complex64, device=device)
    # Both sides of the principal branch, just outside and inside the
    # excluded phase interval. Do not mistake every large angle for a tie.
    for sign in (-1, 1):
        echo[-1, 0, 0] = cmath.rect(0.051, sign * (torch.pi - 0.12))
        outputs = scan.outputs(echo)
        assert all(t.device == echo.device and t.isfinite().all() for t in outputs)
        echo[-1, 0, 0] = cmath.rect(1, sign * (torch.pi - 0.08))
        with pytest.raises(ValueError, match="phase domain"):
            scan.outputs(echo)
    for value in (0, 0.049, -1, float("nan")):
        echo[-1, 0, 0] = value
        with pytest.raises(ValueError, match="phase domain"):
            scan.outputs(echo)


def certify_solution(scan, acquire, op, B, x, probe, candidate):
    """Check the real-pairing solve identities in Sensitivities.lean."""
    A = matrix(scan, False)
    K = B.H @ B + SHIFT * torch.eye(B.shape[1], dtype=B.dtype)
    t = scan.times.double()[:, None, None]
    s = scan.water.cdouble() * torch.exp(
        t * (2j * torch.pi * scan.field.double() - scan.rate.double())
    )
    rhs = B.H @ (A @ s.flatten() + scan.noise.cdouble().flatten())
    d = torch.stack((-4 * t * s, 2j * torch.pi * t * s)).flatten(1).T
    drhs = B.H @ (A @ d)
    # Positive shift bounds the inverse norm. Check the actual reference
    # matrix and evaluate the residual on the computed output in that same matrix.
    assert torch.linalg.eigvalsh(K).min() > SHIFT
    delta = torch.linalg.solve(K, rhs) - x.flatten().cdouble()
    residual = rhs - K @ x.flatten().cdouble()
    assert SHIFT * delta.norm() <= residual.norm()
    assert residual.norm() <= 2e-5 * rhs.norm()
    v = probe.flatten().cdouble()
    direct = (torch.linalg.solve(K, drhs).H @ v).real
    pullback = (drhs.H @ torch.linalg.solve(K.H, v)).real
    torch.testing.assert_close(direct, pullback, atol=1e-12, rtol=1e-12)
    z = candidate.rate.new_zeros(2, requires_grad=True)
    predicted = candidate.solve(z, acquire, op, "implicit")[0]
    (actual,) = torch.autograd.grad(predicted, z, probe.to(z.device))
    torch.testing.assert_close(actual.cpu().double(), pullback, atol=6e-6, rtol=1e-4)


def test_sweep_evidence():
    import json
    from pathlib import Path
    from statistics import median

    from bench.phase_response import LIMITS
    from bench.phase_sweep import cases

    path = Path(__file__).resolve().parents[1] / "docs/design/data/phase-response.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(cases())
    seen = set()
    for r in rows:
        assert r["storage"] in ("bf16", "fp32")
        seen.add((r["size"], r["kind"], r["snr"], r["storage"] == "bf16", r["budget"]))
        assert r["jit"] == 0
        assert r["pre_kib"] <= r["peak_kib"]
        assert r["median_ms"] == median(r["warm_ms"]) > 0
        assert len(r["warm_ms"]) == 5
        assert len(r["steps"]) == 6 and 0 < min(r["steps"]) <= max(r["steps"]) <= 80
        assert 0 <= r["residual"] < 3e-6
        if r["storage"] == "fp32":
            assert 0 <= r["original_residual"] < 3e-6
        for key, limit in LIMITS.items():
            assert 0 <= r["drift"][key] <= limit
            assert 0 <= r["late"][key] <= limit
    assert seen == set(cases())


def test_replay_counts(device):
    if device == "cpu" and (
        _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None
    ):
        pytest.skip("needs CPU lines and solver libraries")
    scan = Scan(5, "cartesian", 30, seed=173294, device=device)
    op = scan.op(False)
    scan.calibrate(op)
    late = scan.products(op, op, 14)
    assert all(t.device == scan.rate.device for t in late)
    assert finite_calls(scan, op, op, late, None) == 14
    assert finite_calls(scan, op, op, late, 4) > 14
    with pytest.raises(ValueError, match="finite"):
        scan.products(op, op, "implicit", 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA stream")
def test_phase_stream():
    # Keep acquisition, replay and the final adjoint on one non-default stream.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scan = Scan(5, "noncartesian", 30, seed=173294, device="cuda")
        op = scan.op(False)
        scan.calibrate(op)
        finite = scan.products(op, op, 14)
        assert all(t.device == stream.device for t in finite)
        assert finite_calls(scan, op, op, finite, 4) > 14
    stream.synchronize()


def test_release_previous_outputs_before_next_implicit_solve():
    import weakref

    from bench.phase_response import _implicit

    class Probe:
        rate = torch.empty(1)
        last = None

        def products(self, acquire, op, mode):
            assert mode == "implicit"
            assert self.last is None or self.last() is None
            value = torch.empty(1)
            self.last = weakref.ref(value)
            return [value]

    scan = Probe()
    result, times = _implicit(scan, None, None, 2, lambda start: 1)
    assert times == [1, 1, 1]
    assert scan.last() is result[0]


def test_device_sweep_rejects_host_outputs_and_compilation(monkeypatch):
    from types import SimpleNamespace

    from bench.phase_response import _check_device

    card = SimpleNamespace(is_cuda=True)
    monkeypatch.setattr(_runtime, "jit_compile_count", lambda: 0)
    assert _check_device([card]) == 0
    with pytest.raises(RuntimeError, match="CUDA"):
        _check_device([card, torch.empty(1)])
    monkeypatch.setattr(_runtime, "jit_compile_count", lambda: 1)
    with pytest.raises(RuntimeError, match="compiler-free"):
        _check_device([card])
