"""CPU experiment for #259. Compare CG with an opt-in circulant proposal."""

import json
import math
import statistics
import time

import mrlang as mr
import torch
from mrlang import _precond
from test_precond import disc, problem, smooth_maps


def proposal(normal, b, lam, iters):
    """Only for the normal constructed from the encoding in measure()."""
    bounds = torch.finfo(torch.float32)
    if not bounds.tiny <= lam <= bounds.max:
        return None, "no finite positive normal-range shift"
    chosen = _precond.chosen(normal, b, b.device, iters)
    if chosen is None:
        return None, "existing structure, cost or memory guard"
    return chosen, "shifted normal with circulant"


def screened(normal, b, lam, iters):
    """Estimate spectral spread along b before spending setup on a circulant."""
    bounds = torch.finfo(torch.float32)
    if not bounds.tiny <= lam <= bounds.max:
        return None, "no finite positive normal-range shift"
    if iters < _precond._LEAST or not _precond.held(normal, b):
        return None, "structure or iteration guard"
    flat = b.flatten()
    energy = torch.vdot(flat, flat).real
    if not energy > 0:
        return None, "no signal"
    scale = float(torch.vdot(flat, normal(b).flatten()).real / energy)
    if not math.isfinite(scale) or 1 + scale / lam < _precond._LEAST**2:
        return None, "small or unknown sampled spread"
    return proposal(normal, b, lam, iters)


def trial(normal, b, lam, iters, tol, policy):
    """Time setup and solve, checking the original residual outside the timer."""
    start = time.perf_counter()
    pre, reason = (
        policy(normal, b, lam, iters) if policy is not None else (None, "plain")
    )
    built = time.perf_counter()
    x = mr.cg(normal, b, lam=lam, iters=iters, tol=tol, precond=pre)
    end = time.perf_counter()
    error = float((normal(x) + lam * x - b).norm() / b.norm())
    return x, dict(
        reason=reason,
        setup_ms=1000 * (built - start),
        total_ms=1000 * (end - start),
        spectrum_bytes=0 if pre is None else pre.spectrum.nbytes,
        residual=error,
    )


def measure(encoding, b, lam, iters=300, tol=1e-5, repeats=3, policy=proposal):
    normal = encoding.N

    samples = {"plain": [], "auto": []}
    answers = {}
    for i in range(repeats + 1):
        for name in reversed(samples) if i % 2 else samples:
            x, record = trial(
                normal, b, lam, iters, tol, policy if name == "auto" else None
            )
            if i:
                samples[name].append(record)
                answers[name] = x
    passed = all(r["residual"] <= tol for rows in samples.values() for r in rows)
    times = [
        statistics.median(r["total_ms"] for r in rows) for rows in samples.values()
    ]
    return dict(
        samples=samples,
        reached=passed,
        speedup=times[0] / times[1] if passed else None,
        relative_difference=float(
            (answers["auto"] - answers["plain"]).norm() / answers["plain"].norm()
        ),
    )


def cases(n=64):
    maps = smooth_maps(6, n, n)
    t = torch.linspace(0, 1, 512)
    angle = 2 * math.pi * (4 * t + torch.arange(12)[:, None] / 12)
    trajectory = n / 2 * torch.stack([t * angle.cos(), t * angle.sin()], -1)
    for name, encoding in (
        ("grid", mr.Sense(maps, mask=torch.ones(n, n))),
        ("spiral", mr.Sense(maps, traj=trajectory)),
    ):
        b = encoding.H(encoding(disc(n)))
        yield name, encoding, b, float(mr.max_eig(encoding.N, b))
    for name in ("radial", "basis"):
        yield name, *problem(name, "cpu", n)


if __name__ == "__main__":
    torch.manual_seed(259)
    torch.set_num_threads(1)
    for name, encoding, b, top in cases():
        result = measure(encoding, b, top * 1e-3)
        print(json.dumps(dict(name=name, **result), allow_nan=False), flush=True)
