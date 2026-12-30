"""Private, explicitly delegated CPU SENSE solver and factor selection."""

from typing import NamedTuple

from . import _least_squares as ls


class Decision(NamedTuple):
    result: ls.LeastSquaresResult
    precision: str | None
    peak_gram_bytes: int
    refusals: tuple[str, ...]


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
    pinned = method == "direct" or precision != "auto"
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
            if max_gram_bytes is not None:
                tile = min(tile, max_gram_bytes // per_site)
            if not tile:
                refusals.append(f"{kind} Gram needs at least {per_site} bytes")
                continue
            peak = max(peak, tile * per_site)
            try:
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
                    return Decision(result, kind, peak, tuple(refusals))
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
        max_state_bytes=max_state_bytes,
    )
    if not result.converged:
        raise FloatingPointError("CG failed original normal residual")
    return Decision(result, None, peak, tuple(refusals))
