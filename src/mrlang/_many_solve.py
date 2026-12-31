"""Amortize a fixed direct Mix factorization over independent acquisitions."""

import math

import torch

from . import _least_squares as ls
from . import _stream
from ._linop import LinearOperator, Mix, _Adjoint, as_given
from ._precision_solve import Decision, LeastSquares, _budget, solve


def _split(a, data, damp, accuracy, decision):
    # A small RHS can be swamped by a large neighbor in a batch norm.
    # Check every equation, with no averaging of the stopping scales.
    axes = tuple(range(1, data.ndim))

    def norms(y):
        return torch.linalg.vector_norm(y, dim=axes, dtype=torch.complex128).tolist()

    result = decision.result
    with _stream.reserve(data, result.state_bytes / data.nbytes):
        initial = norms(a.H(data))
        r = a(result.x) - data
        residual = norms(r)
        normal = norms(torch.add(a.H(r), result.x, alpha=damp**2))
    decisions = []
    for i, x in enumerate(result.x):
        if not (
            math.isfinite(initial[i])
            and math.isfinite(residual[i])
            and normal[i] <= accuracy * initial[i]
        ):
            raise FloatingPointError(f"acquisition {i} failed original normal residual")
        item = result._replace(
            x=x,
            reason=f"shared Mix batch of {len(data)}, {result.reason}",
            residual=residual[i],
            normal_residual=normal[i],
            initial_normal_residual=initial[i],
            forward_calls=result.forward_calls + 1,
            adjoint_calls=result.adjoint_calls + 2,
        )
        decisions.append(decision._replace(result=item))
    return tuple(decisions)


def solve_many(
    problem: LeastSquares,
    *,
    memory: int | str | None = None,
    accuracy: float = 1e-5,
    optimize: str = "latency",
    method: str = "auto",
    precision: str = "auto",
    iters: int = 100,
    check: int = 5,
    recycle: int | None = None,
) -> tuple[Decision, ...]:
    """Solve fixed CPU acquisitions with a common positive damping.

    Explicit method="recycled_cg" with recycle=k projects each new
    acquisition onto at most k prior directions before native CG.
    This accepts paired least-squares encodings, including Cartesian
    SENSE. Reuse lasts only for this call. No automatic reuse or AD.
    Each decision reports the rank used and the next basis action.

    Plain CG, LSQR and LSMR pins run independently on the same supported
    encodings. Direct and automatic selection require Mix or its adjoint.

    Supply data shaped (count, *encoding.oshape). Returns one decision per
    acquisition. Direct solves can share a factorization within the call.
    Every result checks its own original normal residual. Shared decisions
    report the same group storage and application counts. Iterative pins
    retain independent Krylov recurrences. No derivative mode is supported.
    """
    if not isinstance(problem, LeastSquares):
        raise TypeError("expected a LeastSquares problem")
    a, b, damp = problem.encoding, problem.data, problem.damp
    matrix = a.op if type(a) is _Adjoint else a
    recycled = method == "recycled_cg"
    if not recycled and recycle is not None:
        raise ValueError("recycle requires explicit method='recycled_cg'")
    if not isinstance(a, LinearOperator):
        raise TypeError("expected a linear encoding")
    if (
        not recycled
        and method not in ("cg", "lsqr", "lsmr")
        and type(matrix) is not Mix
    ):
        raise TypeError(
            "solve_many requires a fixed dense Mix or its adjoint, or local packed Mix"
        )
    if (
        not isinstance(b, torch.Tensor)
        or b.layout != torch.strided
        or b.ndim != len(a.oshape) + 1
        or not b.shape[0]
    ):
        raise ValueError("need one nonempty leading acquisition axis")
    ls._validate(a, b[0], False)
    ls._settings(damp, accuracy, iters, check, None, True, False)
    if not damp:
        raise ValueError("need positive damping")
    if recycled:
        from . import _recycled_cg

        if precision != "auto" or optimize != "latency":
            raise ValueError("recycled CG uses fixed precision and explicit storage")
        with _stream.memory(budget=_budget(memory), device="cpu"):
            return _recycled_cg.solve(problem, recycle, accuracy, iters, check)
    options = dict(
        accuracy=accuracy,
        optimize=optimize,
        precision=precision,
        iters=iters,
        check=check,
    )
    count = len(b)
    pinned = method == "direct" or precision != "auto"
    grouped = (
        type(matrix) is Mix
        and count > 1
        and optimize == "latency"
        and method in ("auto", "direct")
    )
    if grouped:
        if matrix.packed:
            # Extra right sides cannot make a single global triangle local.
            order = matrix.ishape[matrix.axis]
            grouped = math.prod(matrix.ishape) > order
        else:
            order = min(as_given(matrix).shape[:2])
        grouped = grouped and (pinned or order <= iters)
    refusal = ()
    with _stream.memory(budget=_budget(memory), device="cpu"):
        if grouped:
            # Add an independent leading axis without duplicating weights.
            joint = Mix(
                as_given(matrix),
                (count, *matrix.ishape),
                axis=matrix.axis + 1,
                packed=matrix.packed,
            )
            if type(a) is _Adjoint:
                joint = joint.H
            try:
                decision = solve(
                    LeastSquares(joint, b, damp), method="direct", **options
                )
            except MemoryError as error:
                refusal = (f"shared batch: {error}",)
            except FloatingPointError as error:
                if pinned:
                    raise
                refusal = (f"shared batch: {error}",)
            else:
                # A failure of the independent check is terminal, even
                # when the whole stack passed its aggregate check.
                return _split(joint, b, damp, accuracy, decision)
            del joint

        # Even the last independent solve must fit beside earlier answers.
        image = b[(0,) * b.ndim].expand(a.ishape)
        held = (count - 1) * image.nbytes
        results = []
        with _stream.reserve(image, count - 1):
            for data in b:
                one = solve(LeastSquares(a, data, damp), method=method, **options)
                results.append(
                    one._replace(
                        refusals=refusal + one.refusals,
                        peak_planned_bytes=held + one.peak_planned_bytes,
                    )
                )
        return tuple(results)
