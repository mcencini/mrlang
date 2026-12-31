"""Opt-in joint CPU solver, local factor precision and tile selection."""

import math
import re
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import torch

from . import _least_squares as ls
from . import _poisson, _screened, _stream
from ._autograd import live, tracked
from ._linop import LinearOperator, Mix, _Adjoint, as_given


@dataclass(frozen=True, eq=False)
class LeastSquares:
    """Fixed CPU objective ||encoding(x) - data||² + damp² ||x||².

    Supply a positive damp. The problem holds references to its inputs.
    Each solve checks the current operator and data afresh.
    """

    encoding: LinearOperator
    data: torch.Tensor
    damp: float


class Recycling(NamedTuple):
    limit: int
    rank_used: int
    action: str
    projected_residual: float


class _Proposal(NamedTuple):
    method: str
    reason: str
    state_bytes: int = 0
    preconditioner: str | None = None


class Decision(NamedTuple):
    result: (
        ls.LeastSquaresResult
        | _poisson.PoissonResult
        | _screened.ScreenedResult
        | _Proposal
    )
    precision: str | None
    peak_gram_bytes: int
    refusals: tuple[str, ...]
    tile: int = 0
    peak_planned_bytes: int = 0
    adjoint_tile: int = 0
    preconditioner: str | None = None
    recycling: Recycling | None = None

    @property
    def x(self):
        return self.result.x


@dataclass(frozen=True)
class _Policy:
    damp: float
    method: str
    precision: str
    tol: float
    iters: int
    check: int
    minimal: bool = False
    implicit: bool = False
    trainable: bool = False
    jacobi: bool = False
    require_jacobi: bool = False
    split: str | None = None
    circulant: bool = False
    preview: bool = False
    locked: bool = False
    tile: int | None = None

    @property
    def direct(self):
        return self.method == "direct" or self.precision != "auto"


def _panel_bytes(coils, aliases, single, *, dual=False):
    # Per independent block. Include the complex128 map panel and its
    # conversion (or thin U), Gram and Cholesky (or Vh), plus projection
    # and residual vectors. This models solver arrays, not library scratch.
    factor = 8 if single else 16
    rows, cols = (aliases, coils) if dual else (coils, aliases)
    return (
        (16 + factor) * coils * aliases
        + 2 * factor * aliases**2
        + 16 * (2 * rows + 6 * cols)
    )


def _weak_shift(grid, damp):
    # A single spatial column lower-bounds the largest Gram diagonal.
    # A miss is harmless: every actual tile still checks its own maximum.
    maps = as_given(grid.coils).expand(grid.coils.oshape)
    power = maps[(slice(None),) + (0,) * len(grid.strides)].cdouble().abs().square()
    if grid.gain is not None:
        power.mul_(grid.gain.square())
    scale = float(power.sum()) / grid.count
    return damp**2 <= math.sqrt(torch.finfo(torch.float32).eps) * scale


def _budget(memory):
    if memory is None:
        return _stream.given_budget()
    if isinstance(memory, str):
        if not re.fullmatch(
            r"[0-9]+(?:[.][0-9]+)?(?:[kmg](?:ib|b)?|b)?", memory.strip(), re.I
        ):
            raise ValueError("expected a memory budget in bytes or e.g. '8GiB'")
        try:
            memory = _stream._bytes(memory)
        except OverflowError as exc:
            raise ValueError("memory budget out of range") from exc
    if (
        not isinstance(memory, int)
        or isinstance(memory, bool)
        or not 0 < memory < 2**63
    ):
        raise ValueError("need a positive memory budget in bytes")
    outer = _stream.given_budget()
    return memory if outer is None else min(memory, outer)


def solve(
    problem: LeastSquares | _poisson.PeriodicPoisson | _screened.ScreenedPoisson,
    *,
    memory: int | str | None = None,
    accuracy: float = 1e-5,
    optimize: str = "latency",
    method: str = "auto",
    precision: str = "auto",
    iters: int = 100,
    check: int = 5,
    implicit: bool = False,
    precond: str | None = None,
    tile: int | None = None,
) -> Decision:
    """Solve a LeastSquares, PeriodicPoisson or ScreenedPoisson problem on CPU.

    ScreenedPoisson runs fixed-data double precision CG with optional
    Jacobi or two_level scaling. Check .result for the fine residual
    after rounding to the load dtype, coarse size and product count.

    PeriodicPoisson requires an explicit gauge and supports only direct
    double-precision Fourier inversion on fixed data. Inspect .result for
    the nullity, compatibility defect, gauge defect and original residual.

    LeastSquares requires positive damping and complex64 CPU data.

    Accuracy bounds the final normal residual relative to ||A.H b||. Raise
    on failure. Latency uses structural selection without calibration.
    Memory favors CG for its smaller vector set. Direct accepts pointwise
    normals, fixed dense or packed Hermitian Mix blocks and regular
    Cartesian SENSE. Packed blocks require a real diagonal, ordinary
    storage and enough space for the distinct local matrices.
    Single/double pin the factor precision. Wide Mix and implicit Mix
    require double factors.
    The memory target covers modeled solver arrays and is shared with the
    operator planner. It is not a process memory limit.

    With precond="auto", consider Jacobi for fixed Cartesian SENSE
    without derivatives when CG, LSQR or LSMR is selected. None keeps
    the iteration unscaled. Require scaling with precond="jacobi" and
    an explicit iterative method. For Cartesian samples of a field Mix,
    CG admits precond="field_split" or "schur". With precond="auto",
    eligible CG solves consider Schur scaling when the local blocks
    have sufficient spread. For fixed scalar direct NUFFT or SENSE,
    auto can select a circulant after one directional probe. Request
    precond="circulant" with a pinned Krylov method to require it.
    See .result.reason and .refusals.

    With implicit=True differentiate the converged solution in the data
    and supported full-precision inputs (direct NUFFT points and weights,
    coil maps, diagonal sampling or dense Mix). Trainable encodings
    use CG, pointwise or direct SENSE. Explicit toeplitz=True for CPU
    NUFFT or non-Cartesian SENSE accelerates CG with a direct residual
    check. Memory priority retains direct products.
    Plan both directions under the same budget.
    Alias and Mix adjoints use double precision and report .adjoint_tile.

    With method="direct", tile pins the exact panel size for Mix
    and Cartesian primal solves. Mix reuses the panel on replay.
    Cartesian adjoints have their own double-precision partition.
    Use plan_solve(...).pin() to lock both layouts.

    Inspect .result for method and residuals, .precision and .tile for
    direct factors, .preconditioner for the applied scaling,
    .peak_planned_bytes for the largest modeled attempt
    and .refusals for alternatives rejected during selection.
    """
    return _dispatch(
        problem,
        memory=memory,
        accuracy=accuracy,
        optimize=optimize,
        method=method,
        precision=precision,
        iters=iters,
        check=check,
        implicit=implicit,
        precond=precond,
        tile=tile,
    )


def _dispatch(
    problem: LeastSquares | _poisson.PeriodicPoisson | _screened.ScreenedPoisson,
    *,
    memory: int | str | None = None,
    accuracy: float = 1e-5,
    optimize: str = "latency",
    method: str = "auto",
    precision: str = "auto",
    iters: int = 100,
    check: int = 5,
    implicit: bool = False,
    precond: str | None = None,
    tile: int | None = None,
    preview: bool = False,
    locked: bool = False,
) -> Decision:
    if tile is not None:
        if not isinstance(tile, int) or isinstance(tile, bool) or not 1 <= tile <= 1024:
            raise ValueError("tile must be an integer from 1 to 1024")
        if method != "direct" or not isinstance(problem, LeastSquares):
            raise ValueError("tile requires a direct least-squares method")
        if optimize == "memory" and tile != 1:
            raise ValueError("minimum workspace requires tile=1")
    if isinstance(problem, _screened.ScreenedPoisson):
        ls._settings(0, accuracy, iters, check, None, False, False)
        if (
            implicit is not False
            or method not in ("auto", "cg")
            or precision not in ("auto", "double")
        ):
            raise ValueError(
                "screened systems require fixed data and double precision CG"
            )
        if optimize not in ("memory", "latency"):
            raise ValueError("expected latency or memory")
        if precond not in (None, "auto", "jacobi", "two_level"):
            raise ValueError(
                "expected screened precond=None, auto, jacobi or two_level"
            )
        if method != "cg" and precond not in (None, "auto"):
            raise ValueError("pin CG to require a screened preconditioner")
        with _stream.memory(budget=_budget(memory), device="cpu"):
            result, refusals = _screened.solve(
                problem,
                accuracy,
                iters,
                check,
                precond,
                optimize == "memory",
                _stream.budget(torch.device("cpu")),
                preview=preview,
            )
        return Decision(
            result,
            "double",
            0,
            refusals,
            peak_planned_bytes=result.state_bytes,
            preconditioner=result.preconditioner,
        )
    if isinstance(problem, _poisson.PeriodicPoisson):
        ls._settings(0, accuracy, iters, check, None, False, False)
        if implicit is not False or precond is not None:
            raise ValueError(
                "periodic direct solve requires fixed data and no preconditioner"
            )
        if optimize not in ("memory", "latency"):
            raise ValueError("expected latency or memory")
        if method not in ("auto", "direct") or precision not in ("auto", "double"):
            raise ValueError("periodic systems require direct double precision")
        with _stream.memory(budget=_budget(memory), device="cpu"):
            result = _poisson.solve(
                problem, accuracy, _stream.budget(torch.device("cpu")), preview=preview
            )
        return Decision(result, "double", 0, (), peak_planned_bytes=result.state_bytes)
    if not isinstance(problem, LeastSquares):
        raise TypeError(
            "expected a LeastSquares, PeriodicPoisson or ScreenedPoisson problem"
        )
    a, b, damp = problem.encoding, problem.data, problem.damp
    ls._settings(damp, accuracy, iters, check, None, True, implicit)
    if not damp:
        raise ValueError("need positive damping")
    if optimize not in ("latency", "memory"):
        raise ValueError("expected latency or memory")
    if method not in ("auto", "cg", "lsqr", "lsmr", "direct"):
        raise ValueError("expected auto, direct, cg, lsqr or lsmr")
    if precision not in ("auto", "single", "double"):
        raise ValueError("expected auto, single or double")
    if method not in ("auto", "direct") and precision != "auto":
        raise ValueError("factor precision requires a direct solve")
    if implicit and precision == "single" and not locked:
        raise ValueError("the direct adjoint requires double factor precision")
    if precond is not None:
        if not isinstance(precond, str) or precond not in (
            "auto",
            "jacobi",
            "field_split",
            "schur",
            "circulant",
        ):
            raise ValueError(
                "expected precond=None, 'auto', 'jacobi', 'field_split', "
                "'schur' or 'circulant'"
            )
        if implicit or method == "direct" or precision != "auto":
            raise ValueError(
                "preconditioning requires nonimplicit iteration without factor pins"
            )
        if precond in ("field_split", "schur") and method != "cg":
            raise ValueError("pin CG to require a field split")
        if precond in ("jacobi", "circulant") and method == "auto":
            raise ValueError("pin a Krylov method to require preconditioning")
    policy = _Policy(
        damp,
        method,
        precision,
        accuracy,
        iters,
        check,
        preview=preview,
        locked=locked,
        tile=tile,
        minimal=optimize == "memory",
        jacobi=precond in ("auto", "jacobi"),
        split=precond if precond in ("field_split", "schur") else None,
        require_jacobi=precond == "jacobi",
        circulant=precond == "circulant",
        implicit=implicit,
    )
    if policy.split or policy.circulant:
        # Keep a preconditioner pin out of the separate Toeplitz route.
        return _run(a, b, policy=policy, memory=memory)
    if isinstance(a, LinearOperator) and (
        (implicit and live(a))
        or any(type(f) is ls.NUFFT and f.asked is True for f in a._factors())
    ):
        from . import _encoding_solve

        return _encoding_solve.solve(a, b, policy, memory)
    return _run(a, b, policy=policy, memory=memory)


def _run(a, b, *, policy, memory, replay_cap=None, replay_floor=0):
    weights = ls._validate(a, b, policy.implicit)
    limit = _budget(memory)
    with _stream.memory(budget=limit, device="cpu"):
        cap = _stream.budget(b.device)
        if replay_cap is not None:
            # A surrounding reservation may disappear before backward.
            # Keep the original solver limit and respect any tighter one.
            cap = min(cap, replay_cap)
            if cap < replay_floor:
                raise MemoryError("pinned derivative partition no longer fits")
        decision = _choose(a, b.detach(), policy, cap, replay=replay_cap is not None)
    if policy.implicit and tracked(b) and not policy.preview:
        replay = partial(
            _run,
            policy=replace(policy, method=decision.result.method),
            memory=limit,
            replay_cap=cap,
            replay_floor=(
                replay_floor or decision.peak_planned_bytes if policy.locked else 0
            ),
        )
        x = ls._DataSolution.apply(b, decision.x, a, replay, *weights)
        decision = decision._replace(result=decision.result._replace(x=x))
    return decision


def _pointwise(a, b, policy, cap, replay):
    """Reuse the unitary and diagonal reduction of explicit least_squares."""
    reduction = ls._local_reduction(a, None)
    dual = reduction is None and replay
    if dual:
        reduction = ls._local_reduction(a.H, None)
    if reduction is None or reduction[-1] != "diagonal":
        return None

    # Allow for the image, diagonal, projection and residual check.
    # A data-only adjoint exchanges the input and output sizes, while
    # a parameter sensitivity stays on the original image grid.
    image = math.prod(a.ishape) * b.element_size()
    paired = policy.implicit and not policy.trainable
    state = ls._state_sizes(image, b.nbytes)["cg"]
    peak = ls._selection_sizes(image, b.nbytes, paired)["cg"]
    if peak > cap:
        refusal = f"pointwise direct needs {peak} bytes"
        if policy.direct:
            raise MemoryError(refusal)
    elif policy.preview:
        return Decision(
            _Proposal("direct", "pointwise normal"),
            None,
            0,
            (),
            peak_planned_bytes=peak,
        )
    else:
        try:
            result = ls._normal_solve(
                a,
                b,
                policy.damp,
                policy.tol,
                policy.iters,
                policy.check,
                state,
                "direct",
                "pointwise normal",
                reduction,
                dual,
            )
            if result.converged:
                return Decision(result, None, 0, (), 0, peak)
            del result
            raise FloatingPointError("pointwise direct failed original normal residual")
        except FloatingPointError as error:
            if policy.direct:
                raise
            refusal = str(error)
    # CG uses the same state model, with a smaller paired layout available
    # when only the data is differentiated.
    fallback = _iterate(a, b, policy, "cg", cap, "CG after pointwise refusal")
    return fallback._replace(refusals=(refusal, *fallback.refusals))


def _mix(a, b, policy, cap, dual, reduction):
    """Tile independent Mix solves, with the same tall matrix in reverse."""
    from ._mix_solve import matrix_layout

    local = reduction.local
    matrix = local.op if type(local) is _Adjoint else local
    axis = matrix.axis
    rows, cols = local.oshape[axis], local.ishape[axis]
    image = math.prod(a.ishape) * b.element_size()
    data = b.nbytes
    # Cover the original residual, including both terms of the normal,
    # even when input and output transforms require separate vectors.
    state = 4 * image + 2 * data
    if policy.implicit:
        state = max(state, 4 * data + 2 * image)
    sites = math.prod(local.ishape) // cols
    weights = as_given(matrix)
    # A packed triangle has one leading index. Use a dummy column axis
    # for the same structural broadcast accounting as dense blocks.
    compact, _ = matrix_layout(weights.unsqueeze(1) if matrix.packed else weights)
    matrices = math.prod(compact.shape[2:])
    if matrix.packed:
        state += matrices * rows * cols * weights.element_size()
    if dual and rows == cols and not policy.implicit:
        # A square adjoint can project the RHS in its own orientation.
        reduction = reduction._replace(local=local.H)
        dual = False
    if policy.precision == "single" and dual:
        raise ValueError("single Mix requires a tall or square encoding")
    if policy.precision != "auto":
        kinds = (policy.precision,)
    elif dual or policy.implicit:
        kinds = ("double",)
    else:
        kinds = ("single", "double")

    refusals = []
    peak = planned = 0
    if matrix.packed and sites == 1:
        refusal = "packed expansion requires independent local blocks"
        if policy.direct:
            raise ValueError(refusal)
        refusals.append(refusal)
        kinds = ()
    elif not policy.direct and cols > policy.iters:
        refusals.append("Mix block exceeds iteration limit")
        kinds = ()
    for kind in kinds:
        single = kind == "single"
        # Include the matrix and factor panels, the longer of the primal
        # and dual residual vectors, gather indices and thin SVD scales.
        factor = 8 if single else 16
        matrix_bytes = (16 + factor) * rows * cols + 2 * factor * cols**2 + 64 * cols
        vector_bytes = 16 * (2 * cols + 6 * rows) + 64 * (len(a.ishape) + 2)
        panel = matrix_bytes + vector_bytes
        if cap < state + panel:
            refusals.append(f"{kind} Mix needs at least {state + panel} bytes")
            continue
        # The single-factor image check in runtime/small.h compares
        # residual / ||x|| with shift * tol / (1 + tol). For many
        # independent matrices, sample the first block before paying
        # for a likely retry. A column power is a lower bound on
        # ||M.H M||, not an error bound or a condition estimate.
        wider = 8 * rows * cols + 16 * cols**2
        if (
            single
            and policy.precision == "auto"
            and not matrix.packed
            and matrices >= 32
            and cap >= state + panel + wider
        ):
            first = compact[(slice(None), slice(None)) + (0,) * (compact.ndim - 2)]
            power = (
                torch.linalg.vector_norm(
                    first,
                    dim=0,
                    dtype=(torch.complex128 if first.is_complex() else torch.float64),
                )
                .amax()
                .square()
            )
            target = policy.damp**2 * policy.tol / (1 + policy.tol)
            if float(power) * torch.finfo(torch.float32).eps > target:
                refusals.append("single Mix: first block suggests image error risk")
                continue
        # First pay for one vector per matrix. Once all factors fit,
        # additional right sides need only their own vector workspace.
        room = cap - state
        limit = 1 if policy.minimal else min(1024, sites)
        if policy.tile is not None:
            if policy.tile > sites or (
                policy.tile > matrices and policy.tile % matrices
            ):
                raise ValueError("tile does not partition the Mix right sides")
            limit = policy.tile
        blocks = min(matrices, room // panel, limit)
        tile = blocks
        if blocks == matrices:
            # One column at every position is processed together.
            columns = (room - blocks * matrix_bytes) // (blocks * vector_bytes)
            tile *= min(columns, limit // blocks)
        if policy.tile is not None and policy.tile != tile:
            raise MemoryError("requested Mix tile exceeds workspace")
        extra = blocks * matrix_bytes + tile * vector_bytes
        peak = max(peak, blocks * cols**2 * factor)
        planned = max(planned, state + extra)
        if policy.preview:
            reason = (
                f"independent {rows} by {cols} "
                + ("packed Hermitian" if matrix.packed else "dense Mix")
                + f" blocks along axis {axis}"
            )
            return Decision(
                _Proposal("direct", reason),
                kind,
                peak,
                tuple(refusals),
                tile,
                planned,
                tile if policy.implicit else 0,
            )
        try:
            with _stream.reserve(b, extra / data):
                result = ls._normal_solve(
                    a,
                    b,
                    policy.damp,
                    policy.tol,
                    policy.iters,
                    policy.check,
                    state,
                    "direct",
                    "dense Mix",
                    reduction,
                    dual,
                    alias_tile=tile,
                    single=single,
                )
            if result.converged:
                reverse = tile if policy.implicit else 0
                if not result.initial_normal_residual:
                    kind, peak, tile = None, 0, 0
                return Decision(
                    result, kind, peak, tuple(refusals), tile, planned, reverse
                )
            del result
            refusals.append(f"{kind} Mix failed original normal residual")
        except (FloatingPointError, torch.linalg.LinAlgError) as exc:
            refusals.append(f"{kind} Mix: {exc}")
    if policy.direct:
        error = FloatingPointError if peak else MemoryError
        raise error(", ".join(refusals))
    method, reason = ls._iterative(image, data, True, cap, policy.implicit)
    out = _iterate(a, b, policy, method, cap, reason)
    return out._replace(
        peak_gram_bytes=peak,
        refusals=(*refusals, *out.refusals),
        peak_planned_bytes=max(out.peak_planned_bytes, planned),
    )


def _choose(a, b, policy, cap, *, replay):
    method = policy.method
    if policy.direct or (method == "auto" and not policy.minimal):
        grid = ls._aliases(a, None)
        dual = grid is None and replay
        if dual:
            grid = ls._aliases(a.H, None)
        if grid is not None:
            return _aliases(a, b, grid, policy, budget=cap, dual=dual)
        if not policy.trainable and any(
            type(f.op if type(f) is _Adjoint else f) is Mix for f in a._factors()
        ):
            reduction = ls._reduction(a, None, packed=True)
            if reduction is not None and isinstance(reduction[1], ls._MixReduction):
                return _mix(a, b, policy, cap, *reduction)
        if policy.tile is not None:
            raise ValueError("tile requires Cartesian aliases or local Mix blocks")
        if policy.precision == "auto":
            pointwise = _pointwise(a, b, policy, cap, replay)
            if pointwise is not None:
                return pointwise
        if policy.direct:
            raise ValueError(
                "direct requires a pointwise normal, fixed dense Mix or "
                "regular Cartesian SENSE alias groups. Factor precision "
                "requires alias groups or fixed dense Mix"
            )
    reason = "explicit method"
    if method == "auto":
        if policy.trainable:
            method, reason = "cg", "CG supports image-space encoding sensitivities"
        elif policy.minimal:
            method, reason = "cg", "CG uses the fewest solver vectors"
        else:
            image = math.prod(a.ishape) * b.element_size()
            method, reason = ls._iterative(image, b.nbytes, True, cap, policy.implicit)
    return _iterate(a, b, policy, method, cap, reason)


def _iterate(a, b, policy, method, cap, reason):
    image = math.prod(a.ishape) * b.element_size()
    # Trainable parameter derivatives solve on the original image grid.
    paired = policy.implicit and not policy.trainable
    peak = ls._selection_sizes(image, b.nbytes, paired)[method]
    compact = paired and method == "cg" and (policy.minimal or peak > cap)
    if compact:
        # Either orientation uses four short vectors and one long vector.
        # Check the wide system with three long vectors and one short one.
        short, long = sorted((image, b.nbytes))
        peak = max(4 * short + long, 3 * long + short)
        if short != long:
            reason += ", paired CG on the smaller grid"
    if cap is not None and peak > cap:
        raise MemoryError(f"{method} needs {peak} bytes of solver state")
    attempt = None
    if policy.jacobi or policy.split or policy.circulant:
        from . import _circulant_solve, _field_split, _jacobi_solve

        if policy.circulant or (
            policy.jacobi and not policy.require_jacobi and _circulant_solve.eligible(a)
        ):
            scaling = "circulant"
            attempt = _circulant_solve.attempt(a, b, policy, cap, method)
        elif policy.split or (
            method == "cg" and not policy.require_jacobi and _field_split.eligible(a)
        ):
            scaling = policy.split or "schur"
            attempt = _field_split.attempt(a, b, policy, cap)
        else:
            scaling = "jacobi"
            attempt = _jacobi_solve.attempt(a, b, policy, cap, method)
        if attempt.result is not None:
            return Decision(
                attempt.result,
                None,
                attempt.gram,
                (),
                attempt.tile,
                attempt.peak,
                preconditioner=scaling,
            )
        if policy.require_jacobi or policy.split or policy.circulant:
            if attempt.over_budget:
                raise MemoryError(attempt.refusal)
            raise ValueError(attempt.refusal)
    if policy.preview:
        refusals = () if attempt is None else (attempt.refusal,)
        peak = max(peak, attempt.peak) if attempt is not None else peak
        return Decision(
            _Proposal(method, reason), None, 0, refusals, peak_planned_bytes=peak
        )
    if compact and image > b.nbytes:
        result = ls._normal_solve(
            a,
            b,
            policy.damp,
            policy.tol,
            policy.iters,
            policy.check,
            peak,
            method,
            reason,
            None,
            True,
        )
    else:
        result = ls.least_squares(
            a,
            b,
            damp=policy.damp,
            method=method,
            tol=policy.tol,
            iters=policy.iters,
            check=policy.check,
            max_state_bytes=cap,
        )
    if not result.converged:
        raise FloatingPointError(f"{method.upper()} failed original normal residual")
    refusals = ()
    if attempt is not None:
        peak = max(peak, attempt.peak)
        refusals = (attempt.refusal,)
        result = result._replace(
            adjoint_calls=result.adjoint_calls + attempt.adjoints,
            forward_calls=result.forward_calls + attempt.forwards,
        )
    return Decision(result._replace(reason=reason), None, 0, refusals, 0, peak)


def _adjoint_layout(grid, budget, minimal, *, trainable=False):
    # The dual solve has coil-sized unknowns. Include grouped maps,
    # grouped input and the full coil grid reconstructed before the FFT.
    coils, r = grid.coils.oshape[0], grid.count
    sites = math.prod(grid.coils.ishape)
    image = 8 * sites
    state = (2 * coils + 1) * image
    base = 2 * state
    # Projection and residual vectors now live on the opposite sides.
    panel = _panel_bytes(coils, r, False, dual=True)
    if trainable:
        state = base = (4 + coils) * image
        panel = _panel_bytes(coils, r, False)
    if budget < base + panel:
        raise MemoryError(f"direct adjoint needs at least {base + panel} bytes")
    tile = 1 if minimal else min(1024, sites // r, (budget - base) // panel)
    return state, tile, base + tile * panel


def _adjoint(a, b, grid, policy, layout):
    state, tile, peak = layout
    with _stream.reserve(b, (peak - state) / b.nbytes):
        result = ls._normal_solve(
            a,
            b,
            policy.damp,
            policy.tol,
            policy.iters,
            policy.check,
            state,
            "direct",
            "SENSE adjoint",
            grid,
            True,
            alias_tile=tile,
        )
    if not result.converged:
        raise FloatingPointError("direct adjoint failed original normal residual")
    return Decision(result, "double", tile * 16 * grid.count**2, (), tile, peak)


def solve_aliases(
    a,
    b,
    *,
    damp,
    method="auto",
    precision="auto",
    tol=1e-5,
    iters=100,
    check=5,
    max_gram_bytes=None,
    max_state_bytes=None,
):
    """Solve fixed regular Cartesian SENSE with positive damping.

    Delegate factor precision separately from direct versus CG. A specific
    precision requires direct. The Gram cap limits one explicit matrix tile,
    excluding factorization, projection and operator workspace. A solver
    state cap retains the usual exclusion of direct solves.
    """
    ls._validate(a, b, False)
    ls._settings(damp, tol, iters, check, max_state_bytes, True, False)
    if not damp:
        raise ValueError("need positive damping")
    if method not in ("auto", "direct", "cg"):
        raise ValueError("expected auto, direct or cg")
    if precision not in ("auto", "single", "double"):
        raise ValueError("expected auto, single or double")
    if method == "cg" and precision != "auto":
        raise ValueError("CG has no direct factor precision")
    if max_gram_bytes is not None and (
        not isinstance(max_gram_bytes, int)
        or isinstance(max_gram_bytes, bool)
        or max_gram_bytes < 0
    ):
        raise ValueError("need a nonnegative integer Gram budget")
    grid = ls._aliases(a, None)
    if grid is None:
        raise ValueError("expected regular Cartesian SENSE alias groups")
    policy = _Policy(damp, method, precision, tol, iters, check)
    return _aliases(
        a,
        b,
        grid,
        policy,
        max_gram_bytes=max_gram_bytes,
        max_state_bytes=max_state_bytes,
    )


def _aliases(
    a,
    b,
    grid,
    policy,
    *,
    max_gram_bytes=None,
    max_state_bytes=None,
    budget=None,
    dual=False,
):
    method, precision = policy.method, policy.precision
    pinned = policy.direct
    planned = 0
    refusals = []
    peak = 0
    adjoint_tile = 0
    if policy.implicit:
        try:
            layout = _adjoint_layout(
                grid, budget, policy.minimal, trainable=policy.trainable
            )
        except MemoryError as exc:
            if pinned:
                raise
            refusals.append(str(exc))
            method = "cg"
        else:
            if dual:
                return _adjoint(a, b, grid, policy, layout)
            _, adjoint_tile, adjoint_peak = layout
    if max_state_bytes is not None and method != "cg":
        if pinned:
            raise ValueError("direct workspace is not bounded by max_state_bytes")
        refusals.append("direct excluded by solver state cap")
    elif method == "auto" and not pinned and grid.count > policy.iters:
        refusals.append("alias group exceeds iteration limit")
    elif method != "cg":
        kinds = ("single", "double") if precision == "auto" else (precision,)
        sites = b.numel() // grid.coils.oshape[0]
        size = 2 * sites * b.element_size() + b.nbytes
        for kind in kinds:
            per_site = (8 if kind == "single" else 16) * grid.count**2
            tile = min(1024, sites // grid.count)
            # The grouped coil maps can materialize one extra data-sized
            # array. Leave room for it in addition to the solver vectors.
            panel = _panel_bytes(grid.coils.oshape[0], grid.count, kind == "single")
            base = size + b.nbytes
            if budget is not None:
                if budget < base + panel:
                    refusals.append(
                        f"{kind} direct needs at least {base + panel} bytes"
                    )
                    continue
                if (
                    kind == "single"
                    and precision == "auto"
                    and _weak_shift(grid, policy.damp)
                ):
                    refusals.append("single: weak shift at first map column")
                    continue
                tile = min(tile, (budget - base) // panel)
                if policy.minimal:
                    tile = 1
            if policy.tile is not None:
                if policy.tile > sites // grid.count:
                    raise ValueError("tile exceeds the Cartesian alias count")
                if policy.tile > tile:
                    raise MemoryError("requested Cartesian tile exceeds workspace")
                tile = policy.tile
            if max_gram_bytes is not None:
                tile = min(tile, max_gram_bytes // per_site)
            if not tile:
                refusals.append(f"{kind} Gram needs at least {per_site} bytes")
                continue
            peak = max(peak, tile * per_site)
            extra = b.nbytes + tile * panel if budget is not None else 0
            planned = max(planned, size + extra)
            if policy.preview:
                if policy.implicit:
                    planned = max(planned, adjoint_peak)
                return Decision(
                    _Proposal("direct", f"Cartesian aliases of size {grid.count}"),
                    kind,
                    peak,
                    tuple(refusals),
                    tile,
                    planned,
                    adjoint_tile,
                )
            try:
                with _stream.reserve(b, extra / b.nbytes):
                    result = ls._normal_solve(
                        a,
                        b.detach(),
                        policy.damp,
                        policy.tol,
                        policy.iters,
                        policy.check,
                        size,
                        "direct",
                        "explicit alias selection",
                        grid,
                        False,
                        alias_tile=tile,
                        single=kind == "single",
                    )
                if result.converged:
                    if policy.implicit:
                        planned = max(planned, adjoint_peak)
                    if not result.initial_normal_residual:
                        kind, peak, tile = None, 0, 0
                    return Decision(
                        result, kind, peak, tuple(refusals), tile, planned, adjoint_tile
                    )
                del result
                refusals.append(f"{kind} failed original normal residual")
            except FloatingPointError as exc:
                refusals.append(f"{kind}: {exc}")
        if pinned:
            message = ", ".join(refusals)
            if not peak:
                raise MemoryError(message)
            raise FloatingPointError(message)
    cap = budget if budget is not None else max_state_bytes
    reason = "CG after direct refusal" if refusals else "explicit method"
    out = _iterate(a, b, policy, "cg", cap, reason)
    return out._replace(
        peak_gram_bytes=peak,
        refusals=(*refusals, *out.refusals),
        peak_planned_bytes=max(out.peak_planned_bytes, planned),
    )
