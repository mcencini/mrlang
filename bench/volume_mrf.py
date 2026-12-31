"""CPU volume MRF reconstructions. See docs/design/volume-mrf.md."""

import argparse
import json
import math
import os
import random
import resource
import sys
import traceback
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import mrlang as mr
from mrlang._tune_dictionary import _build, retained_bytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tests"))
from mrf_dictionary import atoms_of  # noqa: E402

CASES = {
    "small": (5, False, 0.062, (256, 256)),
    "real": (5, False, 0.0228, (16, 64, 64)),
    "long": (10, False, 0.0228, (8, 32, 32)),
    "complex": (5, True, 0.0228, (8, 32, 32)),
    "dynamic": (10, False, 0.0228, (8, 32, 32)),
}
CG = 8
STEPS = 3


def forward(maps, mask, truth):
    dims = tuple(range(2, truth.ndim + 1))
    u = torch.fft.ifftshift(maps.cdouble()[:, None] * truth, dim=dims)
    return (
        torch.fft.fftshift(torch.fft.fftn(u, dim=dims, norm="ortho"), dim=dims) * mask
    )


def sample(maps, positions, coefficients, signals):
    """Acquire temporal lines using linearity to transform each tissue only once."""
    points = forward(maps, 1, coefficients)
    z, y = positions.unbind(-1)
    out = 0
    for a, v in enumerate(signals.T):
        out = out + v[None, :, None, None] * points[:, a, z, y, :]
    return out


def phantom(atoms, values, shape, acquisition=None):
    axes = [torch.linspace(-1, 1, d, dtype=torch.float64) for d in shape]
    grid = torch.meshgrid(*axes, indexing="ij")
    y, x = grid[-2:]
    z = grid[0] if len(shape) == 3 else 0
    region = (x.square() + 1.3 * y.square() + 0.29 * z**2 < 0.77).long()
    region[((x - 0.2) ** 2 + 0.7 * (y + 0.17) ** 2 + 0.08 * z**2) < 0.11] = 2
    region[((x + 0.36) ** 2 + 1.6 * (y - 0.13) ** 2 + 0.11 * z**2) < 0.09] = 3
    targets = torch.tensor(
        [[420.0, 45.0], [850.0, 80.0], [1290.0, 93.0], [1900.0, 140.0]]
    )
    which = torch.cdist(targets.log(), values.log()).argmin(1)[region]
    density = torch.polar(0.86 + 0.10 * region + 0.1 * x, 0.3 * x + 0.12 * y + 0.14 * z)
    truth = atoms[which].movedim(-1, 0) * density
    maps = torch.stack(
        [
            1.3 + x,
            (1.3 + y) * torch.exp(1j * (x + z * 0.5)),
            (1.3 - x) * torch.exp(1j * (y + z * 0.4)),
            (1.3 - y) * torch.exp(1j * (x - y)),
        ]
    )
    maps = (maps / maps.norm(dim=0)).cfloat()
    gen = torch.Generator().manual_seed(25410)
    if acquisition is not None:
        basis, simulate = acquisition
        nz, ny, _ = shape
        ids = torch.rand(len(basis.T), nz * ny, generator=gen).argsort(1)[:, :32]
        mask = torch.stack((ids // ny, ids % ny), -1)
        tissues = torch.unique(which)
        signals = simulate(values[tissues].T).cdouble()
        images = density * (which == tissues[:, None, None, None])
        data = sample(maps, mask, images, signals)
        noise = torch.randn(data.shape, dtype=data.dtype, generator=gen)
    else:
        mask = torch.rand(truth.shape[:-1] + (1,), generator=gen) > 0.23
        mask[..., shape[-2] // 2 - 2 : shape[-2] // 2 + 2, :] = True
        data = forward(maps, mask, truth)
        noise = torch.randn(data.shape, dtype=data.dtype, generator=gen) * mask
    data += noise * (0.003 * data.norm() / noise.norm())
    return which, density, truth, maps, mask, data.cfloat()


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def elapsed(start):
    return round(1000 * (perf_counter() - start), 3)


def report(atoms, values, case, method, cap, shape, repeats, acquisition=None):
    start = perf_counter()
    which, density, truth, maps, mask, data = phantom(atoms, values, shape, acquisition)
    phantom_ms = elapsed(start)
    start = perf_counter()
    op = (
        mr.Sense(maps, image_shape=truth.shape, mask=mask)
        if acquisition is None
        else mr.Sense(maps, basis=acquisition[0], positions=mask)
    )
    normal = op.N
    fields = values.log()
    setup_ms = elapsed(start)
    records = []
    for repeat in range(repeats + 1):
        start = perf_counter()
        rhs = op.H(data)
        x0 = mr.cg(normal, rhs, iters=CG, check=CG)
        initial_ms = elapsed(start)
        if not repeat:
            start = perf_counter()
            trials = {}
            if method == "auto":
                example = x0.flatten(1)[
                    :, :: max(1, x0[0].numel() // 2048)
                ].contiguous()
                plan = mr.tune_dictionary(
                    atoms,
                    example,
                    fields,
                    matches=1,
                    projections=STEPS + 1,
                    rounds=3,
                    max_value_rmse=0.05,
                    budget=cap,
                )
                d = plan.dictionary
                trials = {
                    "tested": [t.method for t in plan.trials],
                    "rejected": plan.rejected,
                }
                choice = plan.chosen.method
            else:
                d = _build(method, atoms, fields)
                choice = method
            prior = mr.priors.InDictionary(d)
            setup_d = elapsed(start)
        start = perf_counter()
        x = mr.fista(normal, rhs, prior, x0=x0, step=0.95, iters=STEPS)
        solve_ms = elapsed(start)
        start = perf_counter()
        fit = d.match(x)
        match_ms = elapsed(start)
        records.append(
            dict(
                cg=initial_ms,
                feedback=solve_ms,
                fit=match_ms,
                total=initial_ms + solve_ms + match_ms,
            )
        )
        if repeat < repeats:
            del x, fit, rhs, x0
    high = peak()
    size = retained_bytes(d)
    if cap and size > cap:
        raise MemoryError(size)
    with torch.enable_grad():
        xv = x.detach().requires_grad_()
        start = perf_counter()
        z = prior.prox(xv, 1.0)
        projection_ms = elapsed(start)
        start = perf_counter()
        (vjp,) = torch.autograd.grad(z, xv, z.detach())
        backward_ms = elapsed(start)
        defect = float((vjp - z.detach()).norm() / z.detach().norm())
    derivative_peak = peak()
    err = fit.values.movedim(0, -1).double().exp() / values[which] - 1
    expected = (
        forward(maps, mask, x)
        if acquisition is None
        else sample(maps, mask, x.cdouble(), acquisition[0].T.cdouble())
    )
    metrics = dict(
        t1=float(err[..., 0].square().mean().sqrt()),
        t2=float(err[..., 1].square().mean().sqrt()),
        phase=float(torch.angle(fit.scale * density.conj()).square().mean().sqrt()),
        scale=float((fit.scale - density).norm() / density.norm()),
        residual=float((expected - data).norm() / data.cdouble().norm()),
        image=float((truth - x).norm() / truth.norm()),
    )
    return dict(
        case=case,
        shape=shape,
        atoms=len(atoms),
        method=method,
        choice=choice,
        cap=cap,
        phantom_ms=phantom_ms,
        setup_ms=setup_ms,
        dictionary_ms=setup_d,
        times=records,
        peak_kib=high,
        retained=size,
        errors=metrics,
        projection_ms=projection_ms,
        backward_ms=backward_ms,
        derivative_peak_kib=derivative_peak,
        defect=defect,
        **trials,
    )


def check(row):
    limits = dict(t1=0.025, t2=0.025, scale=0.02, phase=0.02, image=0.02, residual=0.01)
    if (
        not all(0 <= row["errors"][k] <= v for k, v in limits.items())
        or not 0 <= row["defect"] <= 1e-5
    ):
        raise ArithmeticError(row)


def methods(case, tight):
    return (
        ["auto"]
        + ([] if tight else ["ordinary"])
        + ["compact"]
        + (
            ([] if tight else ["compiled"])
            if case in ("long", "dynamic")
            else ["ordered", "regrouped"]
        )
    )


def run(case, method, tight, repeats):
    k, c, step, shape = CASES[case]
    with mr.memory(budget=(32 << 20) if tight else None), torch.no_grad():
        t = perf_counter()
        a, v, *extra = atoms_of(k, c, step, stream=tight, acquisition=case == "dynamic")
        dictionary_ms = elapsed(t)
        after_atom = peak()
        cap = 64 * len(a) if tight else None
        row = report(a, v, case, method, cap, shape, repeats, *extra)
        row["atom_ms"] = dictionary_ms
        row["after_atom_kib"] = after_atom
        row["cold_ms"] = round(
            dictionary_ms
            + row["setup_ms"]
            + row["dictionary_ms"]
            + row["times"][0]["total"],
            3,
        )
        row["warm_ms"] = round(median(r["total"] for r in row["times"][1:]), 3)
        check(row)
        return row


def collect(jobs, execute):
    """Keep imports outside the timers. Each Linux child runs only one arm."""
    random.Random(25420).shuffle(jobs)
    for job in jobs:
        sys.stdout.flush()
        pid = os.fork()
        if pid == 0:
            try:
                torch.set_num_threads(1)
                row = execute(*job)
                print(json.dumps(row, allow_nan=False), flush=True)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        if os.waitpid(pid, 0)[1]:
            raise RuntimeError(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare([json.loads(r) for r in args.compare.read_text().splitlines()])
        return
    if args.repeats < 1:
        parser.error("provide at least one warm repeat")
    collect(
        [
            (c, m, t, args.repeats)
            for c in args.case
            for t in (False, True)
            for m in methods(c, t)
        ],
        run,
    )


def compare(rows):
    expected = {
        (case, t, m) for case in CASES for t in (False, True) for m in methods(case, t)
    }
    if (
        len(rows) != len(expected)
        or {(r["case"], bool(r["cap"]), r["method"]) for r in rows} != expected
    ):
        raise ValueError("incomplete or duplicate matrix")
    for row in rows:
        check(row)
        case = row["case"]
        n = 5075 if case == "small" else 36881
        if (
            tuple(row["shape"]) != CASES[case][-1]
            or row["atoms"] != n
            or row["cap"] not in (None, n * 64)
            or not 0 < row["retained"] <= (row["cap"] or math.inf)
        ):
            raise ValueError(row)
        times = row["times"]
        if (
            len(times) < 2
            or any(not 0 < x < math.inf for r in times for x in r.values())
            or not 0
            < row["after_atom_kib"]
            <= row["peak_kib"]
            <= row["derivative_peak_kib"]
        ):
            raise ValueError(row)
        if row["cold_ms"] != round(
            row["atom_ms"] + row["setup_ms"] + row["dictionary_ms"] + times[0]["total"],
            3,
        ) or row["warm_ms"] != round(median(r["total"] for r in times[1:]), 3):
            raise ValueError(row)
        if row["method"] != "auto" and row["choice"] != row["method"]:
            raise ValueError(row)
    for case in CASES:
        for t in (False, True):
            group = [r for r in rows if r["case"] == case and bool(r["cap"]) == t]
            auto = next(r for r in group if r["method"] == "auto")
            fixed = [r for r in group if r["method"] != "auto"]
            names = {r["method"] for r in fixed}
            if (
                auto["choice"] not in names
                or set(auto["tested"]) - set(auto["rejected"]) != names
            ):
                raise ValueError(auto)
            cols = [case, "tight" if t else "open", auto["choice"]]
            for metric in ("cold_ms", "warm_ms", "peak_kib"):
                best = min(fixed, key=lambda x: x[metric])
                divisor = 1024 if metric == "peak_kib" else 1
                cols.append(
                    f"{auto[metric]/divisor:.1f} / "
                    f"{best[metric]/divisor:.1f} {best['method']}"
                )
            print("| " + " | ".join(cols) + " |")


if __name__ == "__main__":
    main()
