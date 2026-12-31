"""Public solver selection inside a joint stationary Look-Locker fit on CPU."""

import json
import math
from collections import Counter
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch

from bench.echo_integration import OUTER, _candidate, _case, _check, _peak, _products


def case(n, weak=False):
    prior, times, lam, sample = _case(n)
    if not weak:
        return prior, times, lam, sample
    # Short echo train leaves the rate and late amplitude nearly dependent.
    times = times * 0.18
    lam = torch.tensor(0.01)
    r, b, m = prior.cdouble()
    clean = b - (b + m) * torch.exp(-times.double()[:, None, None] * (r.real + 0.04))

    def early(seed):
        g = torch.Generator().manual_seed(941 + seed)
        noise = torch.randn(clean.shape, dtype=clean.dtype, generator=g)
        return (clean + 0.001 * noise).cfloat()

    return prior, times, lam, early


def _stack(v):
    return torch.cat((v.real, v.imag), 0).contiguous()


def local(model, x, y, prior, lam):
    j = model.linearize(x)
    # Independent voxels: a constant direction gives a whole Jacobian column.
    columns = []
    for i, phase in ((0, 1), (1, 1), (1, 1j), (2, 1), (2, 1j)):
        direction = torch.zeros_like(x)
        direction[i] = phase
        columns.append(_stack(j(direction)))
    w = torch.stack(columns, dim=1)
    target = _stack(y - model(x) + j(x - prior))
    return mr.LeastSquares(
        mr.Mix(w, (5, *x.shape[1:])), target.cfloat(), math.sqrt(float(lam))
    )


@torch.no_grad()
def proposal(mode, model, prior, data, lam):
    if mode in ("manual", "custom"):
        return (
            _candidate(model, data, prior, lam, 0 if mode == "manual" else OUTER // 2),
            [],
        )
    cap = 288 * prior[0].numel() if mode == "tight" else None
    method = "auto" if mode == "tight" else mode
    x = prior
    log = []
    for _ in range(OUTER):
        p = local(model, x, data, prior, lam)
        decision = mr.solve(
            p,
            method=method,
            precision="double" if method == "direct" else "auto",
            memory=cap,
            accuracy=1e-6,
            check=1,
            iters=100,
        )
        r = decision.result
        if not r.converged or (cap is not None and decision.peak_planned_bytes > cap):
            raise ArithmeticError(f"unacceptable inner solve: {r.reason}")
        if r.x.imag.count_nonzero():
            raise ArithmeticError("complex update for real coordinates")
        rate, b1, b2, m1, m2 = r.x.real
        x = prior + torch.stack((rate, torch.complex(b1, b2), torch.complex(m1, m2)))
        log.append(
            (
                r.method,
                decision.precision,
                r.iterations,
                r.forward_calls + r.adjoint_calls,
                decision.peak_planned_bytes,
                decision.refusals,
            )
        )
    return x, log


def fit(mode, prior, data, times, lam):
    start = perf_counter_ns()
    model = mr.LookLocker(times, prior.shape[1:])
    x, log = proposal(mode, model, prior, data, lam)
    t = times.detach().requires_grad_()
    penalty = lam.detach().requires_grad_()
    result = mr.implicit_echo_fit(
        mr.LookLocker(t, prior.shape[1:]), data, prior, solution=x, lam=penalty
    )
    accepted = perf_counter_ns()
    (first,) = torch.autograd.grad(result[0].real.mean(), penalty, create_graph=True)
    (mixed,) = torch.autograd.grad(first, t)
    finish = perf_counter_ns()
    values = (result.detach(), first.detach(), mixed.detach())
    return values, log, (accepted - start) / 1e6, (finish - accepted) / 1e6


MODES = ("manual", "custom", "direct", "cg", "auto", "tight")


def verify(values, ref, inputs):
    g, residual = _check(values[0], *inputs)
    errors = [
        float((v - r).norm() / r.norm()) for v, r in zip(values, ref, strict=True)
    ]
    if not (
        g <= 1e-5
        and residual > 0
        and errors[0] <= 1e-5
        and all(e <= 5e-4 for e in errors[1:])
    ):
        raise ArithmeticError(f"stationarity {g}, residual {residual}, errors {errors}")
    return dict(
        stationarity=g,
        residual=residual,
        fit_error=errors[0],
        first_error=errors[1],
        mixed_error=errors[2],
    )


def compare(n=16, weak=False, rounds=6):
    if rounds < 1:
        raise ValueError("use at least one warm round")
    prior, times, lam, sample = case(n, weak)
    rows = {name: [] for name in MODES}
    for seed in range(rounds + 1):
        inputs = prior, sample(seed), times, lam
        offset = seed % len(MODES)
        results = {mode: fit(mode, *inputs) for mode in MODES[offset:] + MODES[:offset]}
        ref = _products("reference", *inputs)
        if not _check(ref[0], *inputs)[0] < 1e-11:
            raise ArithmeticError("reference missed stationarity")
        for mode, (values, log, primal, derivatives) in results.items():
            record = dict(
                seed=seed,
                fit_ms=primal,
                derivatives_ms=derivatives,
                total_ms=primal + derivatives,
                **verify(values, ref, inputs),
            )
            if log:
                record.update(
                    choices=dict(Counter(f"{m}:{p}" if p else m for m, p, *_ in log)),
                    iterations=sum(step[2] for step in log),
                    accepted_products=sum(step[3] for step in log),
                    inner_peak_bytes=max(step[4] for step in log),
                    refusals=dict(
                        Counter(reason for step in log for reason in step[5])
                    ),
                )
            rows[mode].append(record)
    p = local(mr.LookLocker(times, prior.shape[1:]), prior, inputs[1], prior, lam)
    w = p.encoding.weights.permute(2, 3, 0, 1).double()
    worst = float(torch.linalg.cond(w.mH @ w + lam * torch.eye(5)).max())
    summary = {}
    for mode, records in rows.items():
        peak = _peak(lambda mode=mode: fit(mode, *inputs))
        summary[mode] = dict(
            peak_tensor_bytes=peak,
            records=records,
            **{
                k: median(r[k] for r in records[1:])
                for k in ("fit_ms", "derivatives_ms", "total_ms")
            },
        )
    return dict(
        grid=n,
        early=weak,
        initial_max_condition=worst,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        outer_steps=OUTER,
        tight_inner_budget=288 * n * n,
        results=summary,
    )


if __name__ == "__main__":
    for weak in (False, True):
        print(json.dumps(compare(weak=weak), allow_nan=False), flush=True)
