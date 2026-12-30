"""Audit dictionary rounding for final matching and iterative SENSE reconstruction."""

import json
import resource
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench.dictionary_half import load, store
from bench.toeplitz_int8 import pack

FORMATS = ("fp32", "fp16", "bf16", "int8")
# Development comparison limits on drift relative to the FP32 run.
RATE_LIMIT = 0.02
SCALE_LIMIT = 0.01
PHASE_LIMIT = 0.01
AMBIGUOUS = 2e-6


def quantize(atoms, storage):
    if storage == "int8":
        raw = torch.view_as_real(atoms) if atoms.is_complex() else atoms
        codes, scales = pack(raw, raw[0].numel())
        wide = (codes.float() * scales).view_as(raw)
        decoded = torch.view_as_complex(wide) if atoms.is_complex() else wide
        return decoded, codes.nbytes + scales.nbytes
    packed = store(
        atoms,
        {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[storage],
    )
    return load(packed, atoms.is_complex()), packed.nbytes


def fixture(seed, complex_rows, snr, *, count=400):
    import mrlang as mr

    gen = torch.Generator().manual_seed(seed)
    n = 24
    t = torch.arange(1, 41, dtype=torch.float64) * 0.05
    rates = torch.linspace(0.3, 6, count, dtype=torch.float64)

    def signals(r):
        y = 1 - 1.8 * torch.exp(-r[:, None] * t)
        return y * torch.exp(0.3j * r[:, None] * t) if complex_rows else y

    table = signals(rates)
    basis = torch.linalg.svd(table, full_matrices=False)[2][:4]
    kind = torch.complex64 if complex_rows else torch.float32
    atoms = (table @ basis.mH).to(kind)
    truth = (
        (0.45 + 5.4 * torch.rand(4, 4, generator=gen, dtype=torch.float64))
        .repeat_interleave(6, 0)
        .repeat_interleave(6, 1)
    )
    scale = torch.polar(
        0.75 + 0.5 * torch.rand(n, n, generator=gen),
        torch.linspace(-2, 2, n).expand(n, n),
    )
    image = (signals(truth.flatten()) @ basis.mH).mT.reshape(4, n, n).cfloat() * scale
    maps = torch.randn(3, 4, 4, dtype=torch.complex64, generator=gen)
    maps = torch.nn.functional.interpolate(
        torch.view_as_real(maps).movedim(-1, 1), (n, n), mode="bicubic"
    )
    maps = torch.view_as_complex(maps.movedim(1, -1).contiguous())
    maps /= maps.norm(dim=0)
    mask = (torch.rand(40, n, 1, generator=gen) < 0.2).expand(-1, -1, n)
    op = mr.Sense(maps, basis=basis.cfloat(), mask=mask)
    data = op(image)
    if snr:
        noise = torch.randn(data.shape, dtype=data.dtype, generator=gen) * mask
        data += noise * (data.norm() / noise.norm() * 10 ** (-snr / 20))
    return op, data, atoms, rates, truth, image


def oracle(atoms, x, index):
    """Tile the exhaustive FP64 reference, keeping two best scores per voxel."""
    d = atoms.cdouble()
    unit = d / d.norm(dim=1, keepdim=True)
    ids = index.flatten().long()
    errors = []
    gaps = []
    best = []
    corr = unit.conj()
    for a, v in enumerate(x.flatten(1).cdouble().split(16, dim=1)):
        scores = (corr @ v).abs() / v.norm(dim=0).clamp_min(1e-30)
        top = scores.topk(2, dim=0).values
        best.append(scores.argmax(0))
        gaps.append(top[0] - top[1])
        actual = ids[16 * a : 16 * a + v.shape[1]]
        errors.append(top[0] - scores.gather(0, actual[None])[0])
    return torch.cat(best), torch.cat(gaps), torch.cat(errors)


def metrics(atoms, rates, truth, image, x, fit, ref):
    idx = fit.index.long()
    rates_out = rates[idx]
    err = rates_out - truth
    delta = rates_out - rates[ref.index.long()]
    phase = torch.angle(fit.scale * ref.scale.conj())
    ids, gap, loss = oracle(atoms, x, idx)
    mismatch = ids != idx.flatten()
    if (mismatch & (gap > AMBIGUOUS)).any() or float(loss.max()) > AMBIGUOUS:
        raise AssertionError("exhaustive FP32 winner outside score tolerance")
    selected = atoms[idx].cdouble()
    expected = (selected.conj() * x.movedim(0, -1).cdouble()).sum(
        -1
    ) / selected.abs().square().sum(-1)
    torch.testing.assert_close(fit.scale.cdouble(), expected, atol=2e-6, rtol=2e-6)
    drift = float(delta.square().mean().sqrt())
    scale = float((fit.scale - ref.scale).norm() / ref.scale.norm())
    angle = float(phase.square().mean().sqrt())
    return dict(
        changed=int((idx != ref.index).sum()),
        bias=float(err.mean()),
        rmse=float(err.square().mean().sqrt()),
        rate_drift=drift,
        scale_drift=scale,
        phase_rms=angle,
        image_rel=float((x - image).norm() / image.norm()),
        ambiguous=int((gap <= AMBIGUOUS).sum()),
        fp64_changes=int(mismatch.sum()),
        score_loss=float(loss.max()),
        passed=drift <= RATE_LIMIT and scale <= SCALE_LIMIT and angle <= PHASE_LIMIT,
    )


@torch.enable_grad()
def check_vjp(prior, atoms, x, fit):
    """Check the selected-atom derivative, including complex phase."""
    v = x.detach().clone().requires_grad_()
    probe = x.roll(1, dims=0)
    projected = prior.prox(v, 1.0)
    (grad,) = torch.autograd.grad(projected, v, probe)
    row = atoms[fit.index.long()].cdouble()
    unit = row / row.norm(dim=-1, keepdim=True)
    ref = (
        unit * (unit.conj() * probe.movedim(0, -1).cdouble()).sum(-1, keepdim=True)
    ).movedim(-1, 0)
    torch.testing.assert_close(grad.cdouble(), ref, rtol=3e-6, atol=3e-6)
    return float((grad.cdouble() - ref).abs().max())


@torch.no_grad()
def measure(seed, complex_rows, snr):
    import mrlang as mr

    op, data, atoms, rates, truth, image = fixture(seed, complex_rows, snr)
    reference = {}
    for storage in FORMATS:
        start = perf_counter_ns()
        rows, payload = quantize(atoms, storage)
        d = mr.Dictionary(rows, rates[:, None])
        b = op.H(data)
        initial = mr.cg(op.N, b, iters=8)
        final = d.match(initial)
        fit_ms = (perf_counter_ns() - start) / 1e6
        prior = mr.priors.InDictionary(d)
        x = mr.fista(op.N, b, prior, x0=initial.clone(), iters=40, step=0.95)
        inside = d.match(x)
        total_ms = (perf_counter_ns() - start) / 1e6
        if storage == "fp32":
            fixed = x.clone()
        post = d.match(fixed)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record = dict(
            seed=seed,
            complex=complex_rows,
            snr_db=snr,
            storage=storage,
            packed_bytes=payload,
            fit_ms=fit_ms,
            total_ms=total_ms,
            peak_kib=peak,
        )
        record["vjp_max"] = check_vjp(prior, rows, initial, final)
        record["residual"] = float((op(x) - data).norm() / data.norm())
        record["decoded_bytes"] = rows.nbytes
        record["dictionary_bytes"] = (
            rows.nbytes + d._unit.nbytes + d._over.nbytes + rates.nbytes
        )
        for stage, signal, fit in (
            ("final", initial, final),
            ("post", fixed, post),
            ("iterative", x, inside),
        ):
            if storage == "fp32":
                reference[stage] = fit
            record[stage] = metrics(
                rows, rates, truth, image, signal, fit, reference[stage]
            )
        yield record


def main():
    from mrlang import _equation

    torch.set_num_threads(1)
    with patch.object(_equation.Nearest, "whole", 1):
        for complex_rows in (False, True):
            list(measure(254, complex_rows, None))
        for seed in (254, 255):
            for complex_rows in (False, True):
                for snr in (None, 40, 20):
                    for row in measure(seed, complex_rows, snr):
                        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
