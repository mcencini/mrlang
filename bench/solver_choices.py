"""Measure explicit, auto and locked CPU solves against independent MRI products."""

import json
from statistics import median
from time import perf_counter_ns

import torch

from .cartesian_integration import _fft, _phantom
from .noncartesian_integration import _Fourier, _scan


def _case(n, radial):
    import mrlang as mr

    if radial:
        image, maps, k, weights, basis = _scan(n, True)
        ref = _Fourier(maps, k, weights, basis)
        a = mr.Sense(
            maps,
            traj=k,
            weights=weights,
            basis=basis,
            toeplitz=False,
            tolerance=1e-6,
            upsampling=2,
        )
        return a, image, ref.forward, ref.adjoint, 1.0
    maps, mask, image = _phantom(n, True)
    a = mr.Sense(maps, mask=mask)
    c = maps.cdouble()
    return (
        a,
        image,
        lambda x: mask * _fft(c * x),
        lambda y: (c.conj() * _fft(mask * y, inverse=True)).sum(0),
        0.15,
    )


def _custom(normal, rhs):
    # Independent double recurrence on the original normal equation.
    x = torch.zeros_like(rhs)
    r = p = rhs

    def dot(a, b):
        return torch.vdot(a.flatten(), b.flatten()).real

    rr = dot(r, r)
    for count in range(1, 501):
        ap = normal(p)
        alpha = rr / dot(p, ap)
        x = x + alpha * p
        r = r - alpha * ap
        new = dot(r, r)
        if r.norm() <= 1e-11 * rhs.norm():
            return x, count
        p = r + (new / rr) * p
        rr = new
    raise ArithmeticError("reference missed convergence")


def compare(n, radial, memory, rounds=4):
    import mrlang as mr

    if rounds < 2:
        raise ValueError("use at least two rounds")
    a, image, forward, adjoint, damp = _case(n, radial)

    def normal(x):
        return adjoint(forward(x)) + damp**2 * x

    z = image.flip(-1).cdouble()
    expected = forward(z)
    q = normal(z).cfloat()
    b = forward(image.cdouble()).cfloat().contiguous()
    controls = dict(memory=memory, implicit=True, check=2, iters=300, accuracy=1e-5)
    begin = perf_counter_ns()
    task = mr.LeastSquares(a, b, damp)
    plan = mr.plan_solve(task, **controls)
    locked = plan.pin()
    setup = (perf_counter_ns() - begin) / 1e6
    explicit = "lsmr" if radial else "cg"
    rows = {name: [] for name in ("auto", "pin", explicit)}
    oracle = []
    for i in range(-1, rounds):
        data = forward(image.roll(i + 1, -1).cdouble()).cfloat().contiguous()
        rhs = adjoint(data)
        begin = perf_counter_ns()
        ref, count = _custom(normal, rhs)
        if i >= 0:
            oracle.append(((perf_counter_ns() - begin) / 1e6, count))
        order = list(rows)
        turn = i % len(order)
        for name in order[turn:] + order[:turn]:
            y = data.detach().requires_grad_()
            p = mr.LeastSquares(a, y, damp)
            begin = perf_counter_ns()
            if name == "auto":
                out = mr.solve(p, **controls)
            elif name == "pin":
                out = locked.solve(y)
            else:
                out = mr.solve(p, method=explicit, **controls)
            mid = perf_counter_ns()
            (g,) = torch.autograd.grad(out.x, y, q)
            end = perf_counter_ns()
            x = out.x.detach().cdouble()
            err = float((x - ref).norm() / ref.norm())
            residual = float((normal(x) - rhs).norm() / rhs.norm())
            vjp = float((g.cdouble() - expected).norm() / expected.norm())
            if not (
                out.result.converged
                and err < 4e-4
                and residual < 3e-5
                and vjp < 4e-4
                and out.peak_planned_bytes <= memory
            ):
                raise ArithmeticError(name, err, residual, vjp, out.peak_planned_bytes)
            if i >= 0:
                rows[name].append(
                    dict(
                        primal_ms=(mid - begin) / 1e6,
                        total_ms=(end - begin) / 1e6,
                        method=out.result.method,
                        steps=out.result.iterations,
                        precision=out.precision,
                        planned=out.peak_planned_bytes,
                        image=err,
                        residual=residual,
                        vjp=vjp,
                    )
                )
    return dict(
        n=n,
        radial=radial,
        memory=memory,
        inspection_ms=setup,
        oracle=oracle,
        rows=rows,
        median_ms={
            key: median(r["total_ms"] for r in results) for key, results in rows.items()
        },
    )


if __name__ == "__main__":
    for radial, n in ((False, 64), (True, 20)):
        for limit in (128 << 20, (640 if not radial else 320) << 10):
            print(json.dumps(compare(n, radial, limit, rounds=6)), flush=True)
