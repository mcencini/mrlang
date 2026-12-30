"""Stationary Look-Locker fit and time/penalty derivative on synthetic CPU images."""

import argparse
import json
import sys
from statistics import median
from time import perf_counter_ns

import torch

OUTER, CG, NEWTON = 8, 7, 6


def _case(n):
    if n < 4:
        raise ValueError("use at least four pixels per side")
    u = torch.linspace(-1, 1, n, dtype=torch.float64)
    y, x = torch.meshgrid(u, u, indexing="ij")
    tissue = (x.square() + 1.4 * y.square() < 0.5).double()
    rate = 0.82 + 0.25 * tissue + 0.07 * x
    b = (0.9 + 0.14 * tissue) * torch.exp(0.3j * y)
    m = (1.1 + 0.1 * y) * torch.exp(0.2j * x)
    prior = torch.stack((0.94 + 0.03 * y, 0.95 * torch.exp(0.1j * y), 1.05 + 0.01j * x))
    times = torch.tensor([0.04, 0.12, 0.25, 0.48, 0.8, 1.2, 1.8, 2.6])
    clean = b - (b + m) * torch.exp(-times.double()[:, None, None] * rate)

    def acquisition(seed):
        gen = torch.Generator().manual_seed(294 + seed)
        noise = torch.randn(clean.shape, generator=gen, dtype=torch.complex128)
        return (clean + 0.025 * noise).cfloat()

    return prior.cfloat(), times, torch.tensor(1.5), acquisition


def _reference(prior, data, times, lam):
    """Eliminate both complex amplitudes and solve one real equation per pixel."""
    r0, b0, m0 = prior
    t = times[:, None, None]

    def step(rate):
        e = torch.exp(-t * rate)
        u, v = 1 - e, -e
        a, c = u.square().sum(0) + lam, v.square().sum(0) + lam
        d = (u * v).sum(0)
        det = a * c - d.square()

        def solve(z, w):
            return (c * z - d * w) / det, (a * w - d * z) / det

        b, m = solve((u * data).sum(0) + lam * b0, (v * data).sum(0) + lam * m0)
        residual = u * b + v * m - data
        slope = (b + m) * t * e
        projected = (slope.conj() * residual).real
        g = projected.sum(0) + lam * (rate - r0.real)
        # Schur complement of the full Hessian, including residual curvature.
        q = (t * e * residual).sum(0)
        gb, gm = (u * slope).sum(0) + q, (v * slope).sum(0) + q
        db, dm = solve(gb, gm)
        h = lam + (slope.abs().square() - t * projected).sum(0)
        h -= (gb.conj() * db + gm.conj() * dm).real
        return rate - g / h, b, m

    with torch.no_grad():
        rate = r0.real
        for _ in range(NEWTON):
            rate = step(rate)[0]
    # The Newton map has zero rate derivative at the root. Two updates
    # recover the first and second solution derivatives from a detached root.
    for _ in range(2):
        rate = step(rate)[0]
    _, b, m = step(rate)
    return torch.stack((rate, b, m))


@torch.no_grad()
def _candidate(model, data, prior, penalty, compact):
    import mrlang as mr

    x = prior
    if compact:
        x = mr.gauss_newton(
            model, data, prior, iters=compact, cg_iters=CG, damping=0, lam=penalty
        )
    for _ in range(OUTER - compact):
        j = model.linearize(x)
        rhs = j.H(data - model(x)) - penalty * (x - prior)
        x = x + mr.cg(j.N, rhs, iters=CG, lam=penalty, tol=0.0)
    return x


def _products(method, prior, data, times, lam):
    if method == "reference":
        prior, data = prior.cdouble(), data.cdouble()
        times, lam = times.double(), lam.double()
    t = times.detach().requires_grad_()
    penalty = lam.detach().requires_grad_()
    if method == "reference":
        fit = _reference(prior, data, t, penalty)
    else:
        import mrlang as mr

        model = mr.LookLocker(t, prior.shape[1:])
        compact = {"full": 0, "mixed": OUTER // 2}[method]
        candidate = _candidate(model, data, prior, penalty, compact)
        fit = mr.implicit_echo_fit(model, data, prior, solution=candidate, lam=penalty)
    loss = fit[0].real.mean()
    (first,) = torch.autograd.grad(loss, penalty, create_graph=True)
    (mixed,) = torch.autograd.grad(first, t)
    return fit.detach(), first.detach(), mixed.detach()


def _check(fit, prior, data, times, lam):
    x = fit.detach().cdouble().requires_grad_()
    rate, b, m = x
    e = torch.exp(-times.double()[:, None, None] * rate.real)
    r = b - (b + m) * e - data.cdouble()
    objective = r.abs().square().sum() + lam.double() * (x - prior).abs().square().sum()
    (g,) = torch.autograd.grad(objective / 2, x)
    return float(g.norm(dim=0).max()), float(r.detach().norm() / data.cdouble().norm())


def _peak(f):
    # Replay separately so profiling overhead doesn't enter the timings.
    with torch.autograd.profiler.profile(profile_memory=True, use_kineto=True) as p:
        answer = f()
    events = sorted(
        (
            (e.start_ns(), e.nbytes())
            for e in p.kineto_results.events()
            if e.name() == "[memory]"
            and e.device_type() == torch.autograd.DeviceType.CPU
        ),
        key=lambda item: item[0],
    )
    del answer
    live = peak = 0
    for _, size in events:
        live += size
        peak = max(peak, live)
    if not peak:
        raise RuntimeError("no CPU allocation trace")
    return peak


def _errors(values, ref, inputs):
    g, residual = _check(values[0], *inputs)
    errors = [
        float((v - r).norm() / r.norm()) for v, r in zip(values, ref, strict=True)
    ]
    if not (
        g <= 1e-5
        and residual > 0.01
        and errors[0] <= 1e-5
        and errors[1] <= 5e-4
        and errors[2] <= 5e-4
    ):
        raise ArithmeticError(f"stationarity {g}, residual {residual}, errors {errors}")
    return dict(
        stationarity=g,
        residual=residual,
        fit_error=errors[0],
        first_error=errors[1],
        mixed_error=errors[2],
    )


def compare(n=32, *, rounds=6, memory=128 << 20, mixed_first=False):
    import mrlang as mr

    if rounds < 2 or rounds % 2:
        raise ValueError("use an even number of warm rounds")
    start = perf_counter_ns()
    prior, times, lam, sample = _case(n)
    data = sample(0)
    setup_ms = (perf_counter_ns() - start) / 1e6
    rows = {"mixed": [], "full": []} if mixed_first else {"full": [], "mixed": []}
    for seed in range(rounds + 1):
        if seed:
            data = sample(seed)
        inputs = prior, data, times, lam
        pair = {}
        for name in rows if seed % 2 == 0 else reversed(rows):
            start = perf_counter_ns()
            values = _products(name, *inputs)
            pair[name] = (perf_counter_ns() - start, values)
        # Verification is untimed. Check stationarity without eliminating any maps.
        ref = _products("reference", *inputs)
        if not _check(ref[0], *inputs)[0] < 1e-11:
            raise ArithmeticError("reference missed stationarity")
        for name, (elapsed, values) in pair.items():
            rows[name].append(dict(ms=elapsed / 1e6, **_errors(values, ref, inputs)))

    model = mr.LookLocker(times, prior.shape[1:])
    proposal = _candidate(model, data, prior, lam, OUTER)
    uncorrected, _ = _check(proposal, *inputs)
    try:
        mr.implicit_echo_fit(model, data, prior, solution=proposal, lam=lam)
    except ArithmeticError as exc:
        if "stationarity" not in str(exc):
            raise
        rejected = True
    else:
        rejected = False

    rss = None
    if sys.platform.startswith("linux"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    summaries = {}
    for name, records in rows.items():
        peak = _peak(lambda name=name: _products(name, *inputs))
        if peak > memory:
            raise MemoryError(f"{name} peak {peak} exceeds {memory}")
        summaries[name] = dict(
            first_ms=records[0]["ms"],
            median_ms=median(r["ms"] for r in records[1:]),
            peak_tensor_bytes=peak,
            records=records,
        )
    return dict(
        grid=n,
        first_method=next(iter(rows)),
        threads=torch.get_num_threads(),
        setup_ms=setup_ms,
        steps=OUTER,
        cg_per_step=CG,
        compact_steps=OUTER // 2,
        process_peak_rss_bytes=rss,
        budget_bytes=memory,
        compact_only_stationarity=uncorrected,
        compact_only_rejected=rejected,
        reference_penalty_derivative=float(ref[1]),
        reference_mixed=ref[2].tolist(),
        **summaries,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--mixed-first", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(args.size, mixed_first=args.mixed_first), allow_nan=False))
