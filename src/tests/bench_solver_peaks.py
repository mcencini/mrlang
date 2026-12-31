"""One Linux CPU process for each method and budget. Run pinned to one core."""

import argparse
import json
import os
import subprocess
import sys
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time

CASES = {
    "square": (132672, ("gmres", "lsqr", "lsmr")),
    "rectangular": (32768, ("direct", "cg", "lsqr", "lsmr")),
    "coupled": (1867776, ("cg", "field_split", "schur")),
    "coarse": (3359232, ("cg", "jacobi", "two_level")),
}


def peak():
    return getrusage(RUSAGE_SELF).ru_maxrss


def make(case):
    if case == "square":
        return _calibrate(0.01)[:2]
    if case == "rectangular":
        a, b, _ = _sample()
        return mr.LeastSquares(a, b, 0.01)
    if case == "coupled":
        return problem(64)
    return _image(64, 0.001)


def solve(case, task, method, cap):
    if case == "square":
        with mr.memory(budget=cap):
            if method == "gmres":
                r = mr.gmres(
                    *task,
                    restart=4 if cap else 8,
                    tol=1e-5,
                    iters=500,
                    max_state_bytes=cap,
                )
            else:
                r = mr.least_squares(
                    *task,
                    method=method,
                    # Distinct stationarity thresholds, same independent
                    # equation target for all three square methods.
                    tol=2e-6 if method == "lsqr" else 1.9e-6,
                    iters=500,
                    check=1,
                    max_state_bytes=cap,
                )
        return r, r.state_bytes, getattr(r, "restart", 0)
    if case == "rectangular":
        d = mr.solve(task, method=method, memory=cap, accuracy=1e-6, check=1, iters=300)
    else:
        pre = None if method == "cg" else method
        d = mr.solve(
            task,
            method="cg",
            precond=pre,
            memory=cap,
            accuracy=1e-8 if case == "coarse" else 1e-5,
            check=1,
            iters=500,
        )
    return d.result, d.peak_planned_bytes, d.tile


def residual(case, task, x):
    # All checks are outside the timed and peak-memory intervals.
    if case == "square":
        _, _, free, h, rhs = _consistency(0.01)
        assert not x[~free].count_nonzero()
        return (h @ x[free] - rhs).norm() / rhs.norm()
    if case == "rectangular":
        _, _, a, _ = acquisition()
        b = task.data.flatten().cdouble()
        r = a.mH @ (a @ x.flatten() - b) + task.damp**2 * x.flatten()
        return r.norm() / (a.mH @ b).norm()
    if case == "coupled":
        mask, _, mix = task.encoding._factors()
        weights, w = as_given(mask).cdouble(), as_given(mix).cdouble()
        axes = (1, 2)

        def transform(z, fft):
            return torch.fft.fftshift(
                fft(torch.fft.ifftshift(z, dim=axes), dim=axes, norm="ortho"), dim=axes
            )

        def adjoint(z):
            signal = transform(weights.conj() * z, torch.fft.ifft2)
            return (signal[:, None] * w.conj()).sum(0)

        data = task.data.cdouble()
        y = weights * transform((x * w).sum(1), torch.fft.fft2)
        return (adjoint(y - data) + task.damp**2 * x).norm() / adjoint(data).norm()
    active = task.active
    rhs = active * task.load
    assert not x[~active].count_nonzero()
    r = task.shift * x - rhs
    for axis, n in enumerate(x.shape):
        left = x.narrow(axis, 0, n - 1)
        right = x.narrow(axis, 1, n - 1)
        edge = active.narrow(axis, 0, n - 1) & active.narrow(axis, 1, n - 1)
        flux = task.weights[axis] * edge * (right - left)
        r.narrow(axis, 0, n - 1).sub_(flux)
        r.narrow(axis, 1, n - 1).add_(flux)
    return r.norm() / rhs.norm()


def measure(case, method, cap):
    torch.set_num_threads(1)
    before = peak()
    start = perf_counter()
    task = make(case)
    setup = (perf_counter() - start) * 1000
    ready = peak()
    times, cpu = [], []
    for i in range(6):
        wall, used = perf_counter(), process_time()
        r, planned, tile = solve(case, task, method, cap)
        times.append((perf_counter() - wall) * 1000)
        cpu.append((process_time() - used) * 1000)
        if not i:
            cold_peak = peak()
        assert r.converged and (cap is None or planned <= cap)
        if case in ("rectangular", "square"):
            assert getattr(r, "method", "gmres") == method
        elif case == "coarse":
            assert (r.preconditioner or "cg") == method
        else:
            assert r.method == "cg"
            assert ("Schur" in r.reason) == (method == "schur")
            assert ("independent field split" in r.reason) == (method == "field_split")
        products = (
            r.fine_products
            if case == "coarse"
            else r.forward_calls + getattr(r, "adjoint_calls", 0)
        )
        stats = r.iterations, products, planned, tile
        if not i:
            first = stats
        assert first == stats
        if i < 5:
            del r
    total = peak()
    error = float(residual(case, task, r.x.cdouble()))
    goal = {"rectangular": 1e-6, "coarse": 1e-8}.get(case, 1e-5)
    assert error <= goal, (case, method, error)
    print(
        json.dumps(
            dict(
                case=case,
                method=method,
                cap=cap,
                setup_ms=setup,
                first_ms=times[0],
                warm_ms=median(times[1:]),
                warm_cpu_ms=median(cpu[1:]),
                before_kib=before,
                ready_kib=ready,
                cold_kib=cold_peak,
                peak_kib=total,
                planned=planned,
                tile=tile,
                steps=r.iterations,
                products=products,
                residual=error,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", nargs=3)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin to one CPU with taskset")
    if args.row:
        import mrlang as mr
        import torch
        from mrlang._linop import as_given
        from test_field_split import problem
        from test_rectangular_mri import _sample, acquisition
        from test_screened_poisson import _image
        from test_square_mri import _calibrate, _consistency

        family, name, limit = args.row
        if family not in CASES or name not in CASES[family][1]:
            parser.error("choose a method in the selected family")
        with torch.no_grad():
            measure(family, name, int(limit) or None)
    else:
        for family, (limit, methods) in CASES.items():
            for method in methods:
                for budget in (0, limit):
                    subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--row",
                            family,
                            method,
                            str(budget),
                        ],
                        check=True,
                    )
