"""Paired CPU reconstruction with feedback from dictionary projection."""

import json
import resource
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary
from mrlang._tune_dictionary import retained_bytes

from bench.dictionary_reconstruction import PHASE_LIMIT, RATE_LIMIT, SCALE_LIMIT, oracle

BUDGET = 2 << 20
CG, FISTA = 8, 40


def _forward(frames, maps, mask):
    """Independent centered unitary transform, including all sampled coils."""
    axes = (-2, -1)
    image = maps.cdouble()[:, None] * frames
    fft = torch.fft.fft2(torch.fft.ifftshift(image, dim=axes), norm="ortho")
    return torch.fft.fftshift(fft, dim=axes) * mask


def fixture(n, count):
    if n < 4 or n % 4:
        raise ValueError("the patch phantom needs a positive multiple of four")
    gen = torch.Generator().manual_seed(858)
    t = torch.arange(1, 41, dtype=torch.float64) * 0.05
    rates = torch.linspace(0.3, 6, count, dtype=torch.float64)

    def signal(r):
        rt = r[..., None] * t
        return (1 - 1.8 * torch.exp(-rt)) * torch.exp(0.3j * rt)

    table = signal(rates)
    basis = torch.linalg.svd(table, full_matrices=False)[2][:4]
    atoms = (table @ basis.mH).cfloat().contiguous()
    basis = basis.cfloat().contiguous()
    axis = torch.linspace(-1, 1, n, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    maps = torch.stack(
        [1.3 + x, (1.3 + y) * torch.exp(1j * x), (1.4 - x) * torch.exp(1j * y)]
    )
    maps = (maps / maps.norm(dim=0)).cfloat()
    mask = torch.zeros(len(t), n, 1, dtype=torch.bool)
    for frame in mask:
        frame[torch.randperm(n, generator=gen)[: n // 4]] = True

    def scan(i):
        # Simulate the full time course, before four-component truncation.
        rates_map = 0.5 + 5.2 * torch.rand(4, 4, generator=gen, dtype=torch.float64)
        truth = rates_map.repeat_interleave(n // 4, 0).repeat_interleave(n // 4, 1)
        scale = torch.polar(1 + 0.2 * y, x + 0.1 * i)
        frames = signal(truth).movedim(-1, 0) * scale
        data = _forward(frames, maps, mask)
        noise = torch.randn(data.shape, dtype=data.dtype, generator=gen) * mask
        data += noise * (0.01 * data.norm() / noise.norm())
        return truth, data.cfloat()

    def residual(image, data):
        frames = torch.einsum("kt,khw->thw", basis.cdouble(), image.cdouble())
        err = _forward(frames, maps, mask) - data
        return float(err.norm() / data.cdouble().norm())

    return maps, mask, basis, atoms, rates, scan, residual


def _audit(atoms, rates, image, fit, truth, residual, reference):
    # Score the chosen index against every original row, even for FP16.
    ids = fit.index.long()
    _, _, loss = oracle(atoms, image, ids)
    phase = torch.angle(fit.scale.cdouble() * reference.scale.cdouble().conj())
    rate = rates[ids]
    # Check feasibility in the original dictionary, including scale and
    # phase. The compact prior can move a voxel off its unrounded ray.
    fitted = atoms[ids].cdouble().movedim(-1, 0) * fit.scale.cdouble()
    return dict(
        original_fit_error=float((fitted - image).norm() / image.cdouble().norm()),
        relative_data_residual=residual,
        rate_rmse=float((rate - truth).square().mean().sqrt()),
        original_score_loss=float(loss.max()),
        label_changes=int((ids != reference.index).sum()),
        rate_drift=float((rate - rates[reference.index.long()]).square().mean().sqrt()),
        scale_drift=float(
            (fit.scale.cdouble() - reference.scale).norm()
            / reference.scale.cdouble().norm()
        ),
        phase_rms=float(phase.square().mean().sqrt()),
    )


def _accept(row):
    if not (
        row["relative_data_residual"] < 0.05
        and row["rate_rmse"] < 0.1
        and row["original_fit_error"] < 0.001
        and row["original_score_loss"] <= 2e-6
        and row["rate_drift"] <= RATE_LIMIT
        and row["scale_drift"] <= SCALE_LIMIT
        and row["phase_rms"] <= PHASE_LIMIT
    ):
        raise ArithmeticError(f"reconstruction failed the development limits: {row}")


@torch.no_grad()
def compare(n=24, count=4096, rounds=8):
    maps, mask, basis, atoms, rates, scan, residual = fixture(n, count)
    _, example = scan(0)
    start = perf_counter_ns()
    op = mr.Sense(maps, basis=basis, mask=mask)
    normal = op.N
    setup_ms = (perf_counter_ns() - start) / 1e6

    def initialize(data):
        rhs = op.H(data)
        return rhs, mr.cg(normal, rhs, iters=CG, check=CG)

    start = perf_counter_ns()
    _, initial = initialize(example)
    initial_ms = (perf_counter_ns() - start) / 1e6
    plan = mr.tune_dictionary(
        atoms,
        initial,
        rates[:, None],
        matches=1,
        projections=FISTA + 1,
        budget=BUDGET,
        max_value_rmse=RATE_LIMIT,
        rounds=5,
    )
    # Always compare to an actual compact policy, even on a host where
    # calibration picks ordinary storage.
    choice = plan.chosen.method
    compact = (
        plan.dictionary
        if choice != "ordinary"
        else CompactDictionary(atoms, rates[:, None], native=True, ordered=True)
    )
    policies = {"ordinary": mr.Dictionary(atoms, rates[:, None]), "fp16": compact}

    def run(d, data):
        start = perf_counter_ns()
        rhs, x = initialize(data)
        result = mr.fista(
            normal, rhs, mr.priors.InDictionary(d), x0=x, step=0.95, iters=FISTA
        )
        fit = d.match(result)
        return (perf_counter_ns() - start) / 1e6, result, fit

    report = {}
    for name, d in policies.items():
        first, _, _ = run(d, example)
        size = retained_bytes(d)
        if size > BUDGET:
            raise MemoryError("retained dictionary exceeds the common budget")
        report[name] = dict(first_run_ms=first, retained_bytes=size, records=[])
    for i in range(1, rounds + 1):
        truth, data = scan(i)
        order = policies if i % 2 else reversed(policies)
        pair = {name: run(policies[name], data) for name in order}
        for name, (elapsed, image, fit) in pair.items():
            row = _audit(
                atoms,
                rates,
                image,
                fit,
                truth,
                residual(image, data),
                pair["ordinary"][2],
            )
            _accept(row)
            report[name]["records"].append(dict(scan=i, ms=elapsed, **row))
    for section in report.values():
        section["median_ms"] = median(row["ms"] for row in section["records"])
    return dict(
        n=n,
        atoms=count,
        encoding_ms=setup_ms,
        first_adjoint_cg_ms=initial_ms,
        cg_iterations=CG,
        fista_iterations=FISTA,
        dictionary_budget_bytes=BUDGET,
        selected=choice,
        calibration_ms=plan.tuning_ns / 1e6,
        calibration_first_ms={t.method: t.first_ns / 1e6 for t in plan.trials},
        process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **report,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(compare(), allow_nan=False))
