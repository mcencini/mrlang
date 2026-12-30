"""Opt-in joint CPU solver, local factor precision and tile selection."""

import math
import re
from dataclasses import dataclass
from typing import NamedTuple

import torch

from . import _least_squares as ls
from . import _stream
from ._linop import LinearOperator, as_given


@dataclass(frozen=True, eq=False)
class LeastSquares:
    """Fixed CPU objective ||encoding(x) - data||² + damp² ||x||².

    Supply a positive damp. The problem holds references to its inputs.
    Each solve checks the current operator and data afresh.
    """

    encoding: LinearOperator
    data: torch.Tensor
    damp: float


class Decision(NamedTuple):
    result: ls.LeastSquaresResult
    precision: str | None
    peak_gram_bytes: int
    refusals: tuple[str, ...]
    tile: int = 0
    peak_planned_bytes: int = 0

    @property
    def x(self):
        return self.result.x


def _panel_bytes(coils, aliases, single):
    # Per independent block. Include the complex128 map panel and its
    # conversion (or thin U), Gram and Cholesky (or Vh), plus projection
    # and residual vectors. This models solver arrays, not library scratch.
    factor = 8 if single else 16
    return (
        (16 + factor) * coils * aliases
        + 2 * factor * aliases**2
        + 16 * (2 * coils + 6 * aliases)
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
    problem: LeastSquares,
    *,
    memory: int | str | None = None,
    accuracy: float = 1e-5,
    optimize: str = "latency",
    method: str = "auto",
    precision: str = "auto",
    iters: int = 100,
    check: int = 5,
) -> Decision:
    """Solve a positively damped LeastSquares problem on fixed complex64 CPU data.

    Accuracy bounds the final normal residual relative to ||A.H b||. Raise
    on failure. Latency uses structural selection without calibration.
    Memory favors CG for its smaller vector set. A direct pin requires
    regular Cartesian SENSE. Single/double pin the direct factor precision.
    The memory target covers modeled solver arrays and is shared with the
    operator planner. It is not a process memory limit.

    Inspect .result for method and residuals, .precision and .tile for
    direct factors, .peak_planned_bytes for the largest modeled attempt
    and .refusals for alternatives rejected during selection.
    """
    if not isinstance(problem, LeastSquares):
        raise TypeError("expected a LeastSquares problem")
    a, b, damp = problem.encoding, problem.data, problem.damp
    ls._validate(a, b, False)
    ls._settings(damp, accuracy, iters, check, None, True, False)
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
    pinned = method == "direct" or precision != "auto"
    with _stream.memory(budget=_budget(memory), device="cpu"):
        cap = _stream.budget(b.device)
        if pinned or (method == "auto" and optimize == "latency"):
            grid = ls._aliases(a, None)
            if grid is not None:
                return _aliases(
                    a,
                    b,
                    grid,
                    damp,
                    method,
                    precision,
                    accuracy,
                    iters,
                    check,
                    budget=cap,
                    minimal=optimize == "memory",
                )
            if pinned:
                raise ValueError("direct requires regular Cartesian SENSE alias groups")
        # With a state cap least_squares auto selects only among the
        # iterative methods. The budgeted direct path is handled above.
        smallest = method == "auto" and optimize == "memory"
        result = ls.least_squares(
            a,
            b,
            damp=damp,
            method="cg" if smallest else method,
            allow_normal=True,
            tol=accuracy,
            iters=iters,
            check=check,
            max_state_bytes=cap,
        )
        if not result.converged:
            raise FloatingPointError(f"{result.method} failed original normal residual")
        if smallest:
            result = result._replace(reason="CG uses the fewest solver vectors")
        return Decision(result, None, 0, (), 0, result.state_bytes)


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
    return _aliases(
        a,
        b,
        grid,
        damp,
        method,
        precision,
        tol,
        iters,
        check,
        max_gram_bytes=max_gram_bytes,
        max_state_bytes=max_state_bytes,
    )


def _aliases(
    a,
    b,
    grid,
    damp,
    method,
    precision,
    tol,
    iters,
    check,
    *,
    max_gram_bytes=None,
    max_state_bytes=None,
    budget=None,
    minimal=False,
):
    pinned = method == "direct" or precision != "auto"
    planned = 0
    refusals = []
    peak = 0
    if max_state_bytes is not None and method != "cg":
        if pinned:
            raise ValueError("direct workspace is not bounded by max_state_bytes")
        refusals.append("direct excluded by solver state cap")
    elif method == "auto" and not pinned and grid.count > iters:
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
                if kind == "single" and precision == "auto" and _weak_shift(grid, damp):
                    refusals.append("single: weak shift at first map column")
                    continue
                tile = min(tile, (budget - base) // panel)
                if minimal:
                    tile = 1
            if max_gram_bytes is not None:
                tile = min(tile, max_gram_bytes // per_site)
            if not tile:
                refusals.append(f"{kind} Gram needs at least {per_site} bytes")
                continue
            peak = max(peak, tile * per_site)
            extra = b.nbytes + tile * panel if budget is not None else 0
            planned = max(planned, size + extra)
            try:
                with _stream.reserve(b, extra / b.nbytes):
                    result = ls._normal_solve(
                        a,
                        b.detach(),
                        damp,
                        tol,
                        iters,
                        check,
                        size,
                        "direct",
                        "explicit alias selection",
                        grid,
                        False,
                        alias_tile=tile,
                        single=kind == "single",
                    )
                if result.converged:
                    if not result.initial_normal_residual:
                        return Decision(result, None, 0, tuple(refusals), 0, planned)
                    return Decision(result, kind, peak, tuple(refusals), tile, planned)
                del result
                refusals.append(f"{kind} failed original normal residual")
            except FloatingPointError as exc:
                refusals.append(f"{kind}: {exc}")
        if pinned:
            message = ", ".join(refusals)
            if not peak:
                raise MemoryError(message)
            raise FloatingPointError(message)
    result = ls.least_squares(
        a,
        b,
        method="cg",
        damp=damp,
        tol=tol,
        iters=iters,
        check=check,
        max_state_bytes=budget if budget is not None else max_state_bytes,
    )
    if not result.converged:
        raise FloatingPointError("CG failed original normal residual")
    if refusals:
        result = result._replace(reason="CG after direct refusal")
    return Decision(
        result, None, peak, tuple(refusals), 0, max(planned, result.state_bytes)
    )
