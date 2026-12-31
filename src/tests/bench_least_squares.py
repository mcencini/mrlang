"""Product and state costs for small complex least squares, one JSON line per solve.

Run with PYTHONPATH=src python src/tests/bench_least_squares.py and the CPU
solver library. The counted CG callback precludes a fair timing comparison.
State includes the solution, excludes input data and operator temporaries,
and charges CG separately for forming and retaining A.H b. Product counts
include solver checks and RHS formation but exclude the independent audit.
"""

import json

import mrlang as mr
import torch


def problem(condition, seed=290, rows=48, cols=24):
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.complex128)

    left = torch.linalg.qr(rand(rows, cols)).Q
    right = torch.linalg.qr(rand(cols, cols)).Q
    spectrum = condition ** -torch.linspace(0, 1, cols, dtype=torch.double)
    matrix = (left * spectrum) @ right.mH
    data = matrix @ rand(cols) + 1e-4 * rand(rows)
    return matrix.cfloat().contiguous(), data.cfloat()


@torch.no_grad()
def compare(condition, damp, *, tol=1e-5, iters=100, check=5):
    matrix, data = problem(condition)
    op = mr.Mix(matrix, (matrix.shape[1],), axis=0)
    # Solve the augmented system by SVD on the actual rounded inputs.
    a, b = matrix.cdouble(), data.cdouble()
    eye = torch.eye(a.shape[1], dtype=a.dtype)
    ref = torch.linalg.lstsq(
        torch.cat((a, damp * eye)),
        torch.cat((b, b.new_zeros(a.shape[1]))),
        driver="gelsd",
    ).solution
    initial = (a.mH @ b).norm()
    settings = dict(iters=iters, tol=tol, check=check)

    def report(method, x, steps, forward, adjoint, state, rhs, declared, reported=None):
        x = x.cdouble()
        r = a @ x - b
        normal = (a.mH @ r + damp**2 * x).norm() / initial
        return dict(
            method=method,
            condition=condition,
            damp=damp,
            **settings,
            steps=steps,
            forward=forward,
            adjoint=adjoint,
            products=forward + adjoint,
            state_bytes=state,
            rhs_bytes=rhs,
            total_vector_bytes=state + rhs,
            declared=declared,
            reported_normal=reported,
            converged=bool(normal <= tol),
            relative_normal=float(normal),
            relative_data=float(r.norm() / b.norm()),
            relative_solution_error=float((x - ref).norm() / ref.norm()),
        )

    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return op.H(op(x))

    rhs = op.H(data)
    x = mr.cg(counted, rhs, lam=damp**2, **settings)
    yield report("cg", x, calls, calls, calls + 1, 4 * x.nbytes, rhs.nbytes, None)
    del x, rhs
    for solve in (mr.lsqr, mr.lsmr):
        result = solve(op, data, damp=damp, **settings)
        yield report(
            result.method,
            result.x,
            result.iterations,
            result.forward_calls,
            result.adjoint_calls,
            result.state_bytes,
            0,
            result.converged,
            result.normal_residual / result.initial_normal_residual,
        )
        del result


if __name__ == "__main__":
    torch.set_num_threads(1)
    for condition in (10, 1000, 100000):
        for damp in (0.0, 0.01):
            for row in compare(condition, damp):
                print(json.dumps(row, allow_nan=False), flush=True)
