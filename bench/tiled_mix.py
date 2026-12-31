"""Uneven real voxelwise matrices and a small independent Toeplitz audit."""

import json
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch

from bench.echo_integration import _peak
from bench.toeplitz_int8 import RANK, SIZE, N, expand, matrix, problem, rel

MODES = (
    "fp32",
    "fp16",
    "bf16",
    "int8:global",
    "int8:row",
    "int8:block",
    "int8:row_block",
)


def plan(w, name, tile):
    storage, _, scale = name.partition(":")
    return mr.plan_tiled_mix(
        mr.Mix(w, w.shape[1:]),
        storage=storage,
        scaling=scale or None,
        tile=tile,
        max_error=100,
    )


def inner(a, b):
    return torch.vdot(a.cdouble().flatten(), b.cdouble().flatten())


def compare(k, sites=4757, tile=257):
    g = torch.Generator().manual_seed(960)
    m = k + 3
    w = torch.randn(m, k, sites, generator=g) / k**0.5
    w *= 2 ** torch.linspace(-4, 4, m)[:, None, None]
    w *= 2.0 ** ((torch.arange(sites) // tile) % 5 - 2)
    x = torch.randn(k, sites, generator=g, dtype=torch.complex64)
    y = torch.randn(m, sites, generator=g, dtype=x.dtype)
    exact = (w * x.cdouble()).sum(1)
    normal = (w * exact[:, None]).sum(0)
    modes = {}
    records = {}
    for name in MODES:
        start = perf_counter_ns()
        p = modes[name] = plan(w, name, tile)
        ready = perf_counter_ns()
        f = p(x)
        first = perf_counter_ns()
        b = p.vjp(y)
        n = p.normal(x)

        gap = float((inner(f, y) - inner(x, b)).abs() / (f.norm() * y.norm()))
        energy = float((inner(x, n) - inner(f, f)).abs() / inner(f, f).real)
        if gap > 1e-6 or energy > 1e-6 or not torch.equal(n, p.vjp(f)):
            raise ArithmeticError("inconsistent product")
        diff = (f - exact).norm(dim=1) / exact.norm(dim=1)
        peak = _peak(lambda p=p: p.normal(x))
        records[name] = dict(
            setup_ms=(ready - start) / 1e6,
            first_ms=(first - ready) / 1e6,
            retained_bytes=p.retained_bytes,
            workspace_bytes=p.workspace_bytes,
            normal_tensor_peak=peak,
            forward_passes=p._push.passes,
            reverse_passes=p._pull.passes,
            adjoint_gap=gap,
            energy_gap=energy,
            relative=rel(f, exact),
            worst_row=float(diff.max()),
            normal_relative=rel(n, normal),
            normal_ms=[],
        )
    # Compare against an untiled original product using the same CPU backend.
    op = mr.Mix(w, x.shape)
    start = perf_counter_ns()
    full = mr.plan_precision(op.N, expected_uses=8)
    ready = perf_counter_ns()
    n = full.operator(x)
    first = perf_counter_ns()
    records["untiled"] = dict(
        setup_ms=(ready - start) / 1e6,
        first_ms=(first - ready) / 1e6,
        retained_bytes=full.retained_bytes,
        workspace_bytes=full.workspace_bytes,
        normal_relative=rel(n, normal),
        normal_ms=[],
    )
    calls = {name: p.normal for name, p in modes.items()}
    calls["untiled"] = full.operator
    names = list(calls)
    for i in range(len(names)):
        for name in names[i:] + names[:i]:
            start = perf_counter_ns()
            answer = calls[name](x)
            records[name]["normal_ms"].append((perf_counter_ns() - start) / 1e6)
            del answer
    for v in records.values():
        v["median_ms"] = median(v["normal_ms"])
    return dict(
        rank=k,
        rows=m,
        sites=sites,
        tile=tile,
        threads=torch.get_num_threads(),
        results=records,
    )


def toeplitz(samples):
    weights, A, data, x = problem(samples, 254)
    gram = A.mH @ A
    grid = expand(weights).contiguous()
    rhs = A.mH @ data.cdouble()
    eye = torch.eye(SIZE, dtype=gram.dtype)
    records = {}
    for name in MODES:
        p = plan(grid, name, 37)
        # Reconstruct the represented transfer from generated column products.
        direction = torch.eye(RANK, dtype=x.dtype)[:, :, None, None].expand(
            -1, -1, 2 * N, 2 * N
        )
        transfer = torch.stack([p(e) for e in direction], dim=1)
        H = matrix(transfer)
        v = x.view(RANK, N, N).requires_grad_()
        spectrum = torch.fft.fft2(v, s=(2 * N, 2 * N))
        result = torch.fft.ifft2(p(spectrum))[..., :N, :N].reshape(-1)
        probe = torch.randn(
            SIZE, dtype=x.dtype, generator=torch.Generator().manual_seed(12)
        )
        (grad,) = torch.autograd.grad(result, v, probe)
        jvp = rel(result, H @ x.cdouble())
        vjp = rel(grad.reshape(-1), H.mH @ probe.cdouble())
        if max(jvp, vjp) > 2e-6:
            raise ArithmeticError("generated transfer differs from dense reference")
        delta = float((H - gram).norm())
        symmetric = torch.equal(transfer, transfer.transpose(0, 1))
        row = records[name] = dict(
            direct_relative=rel(H, gram),
            direct_frobenius=delta,
            hermitian=rel(H, H.mH),
            symmetric=symmetric,
            jvp=jvp,
            vjp=vjp,
            min_eigenvalue=float(torch.linalg.eigvalsh(H).min()) if symmetric else None,
        )
        for shift in (0.001, 0.1):
            # A.H A is PSD. The Frobenius error bounds the induced error.
            accept = symmetric and delta < shift
            chosen = H if accept else gram
            reference = torch.linalg.solve(gram + shift * eye, rhs)
            image = torch.linalg.solve(chosen + shift * eye, rhs)
            row[str(shift)] = dict(
                route="transfer" if accept else "direct",
                image_relative=rel(image, reference),
            )
    return dict(samples=samples, rank=RANK, seed=254, results=records)


if __name__ == "__main__":
    for k in (3, 7, 12):
        print(json.dumps(compare(k), allow_nan=False), flush=True)
    for samples in (20, 80):
        print(json.dumps(toeplitz(samples), allow_nan=False), flush=True)
