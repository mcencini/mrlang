"""Inspect a numerical choice before running the same CPU solver guards."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import torch

from . import _least_squares as ls
from . import _stream
from ._autograd import live
from ._poisson import PeriodicPoisson
from ._precision_solve import LeastSquares, _dispatch, solve
from ._screened import ScreenedPoisson
from ._tune_least_squares import _versions


@dataclass(frozen=True)
class ProblemFacts:
    objective: str
    prior: str
    constraints: str
    operator: str
    derivative: str
    parameters: str
    spectral_floor: float
    # A shift bounds the spectrum from below but cannot certify a condition number.
    condition_number: float | None = None
    separation: str | None = None


@dataclass(frozen=True)
class SolveOptions:
    memory: int | str | None = None
    accuracy: float = 1e-5
    optimize: str = "latency"
    method: str = "auto"
    precision: str = "auto"
    iters: int = 100
    check: int = 5
    implicit: bool = False
    precond: str | None = None
    tile: int | None = None


@dataclass(frozen=True)
class Recommendation:
    method: str
    preconditioner: str | None
    precision: str | None
    tile: int
    adjoint_tile: int
    peak_planned_bytes: int
    reason: str
    refusals: tuple[str, ...]


def _facts(p, implicit):
    if isinstance(p, LeastSquares):
        params = live(p.encoding)
        derivative = "converged solution" if implicit else "none"
        return ProblemFacts(
            "minimize ||A x - b||² + damp² ||x||²",
            "isotropic quadratic",
            "none",
            "linear map, strictly convex quadratic, positive definite damped normal",
            derivative,
            (
                "fit x, trainable encoding and data"
                if params
                else "fit x, fixed encoding"
            ),
            p.damp**2,
        )
    if isinstance(p, PeriodicPoisson):
        return ProblemFacts(
            (
                "minimize ||G x - data||²"
                if p.formulation == "least_squares"
                else "G.H G x = data"
            ),
            "none",
            f"{p.gauge} on each connected component",
            "linear periodic differences, semidefinite normal, unique after gauge",
            "none",
            "fit x, fixed differences and component mask",
            0.0,
        )
    return ProblemFacts(
        "(shift I + D.H W D) x = active * load",
        "screened quadratic with nonnegative face weights",
        "inactive pixels fixed to zero",
        "linear positive definite screened diffusion",
        "none",
        "fit x, fixed weights and active mask",
        p.shift,
    )


def _recommend(problem, options):
    decision = _dispatch(problem, preview=True, **asdict(options))
    r = decision.result
    return Recommendation(
        r.method,
        decision.preconditioner,
        decision.precision,
        decision.tile,
        decision.adjoint_tile,
        decision.peak_planned_bytes,
        r.reason,
        decision.refusals,
    )


def _revision(problem):
    if isinstance(problem, LeastSquares):
        a = problem.encoding
        versions = _versions(a)
        if versions is None and not live(a):
            raise ValueError("solver planning requires versioned weights")
        tensors = list(ls._sources(a))
        transforms = []
        for f in a._factors():
            op = f.op if type(f) is ls._Adjoint else f
            given = vars(op).get("_live")
            if given is not None:
                tensors.extend(given if isinstance(given, tuple) else (given,))
            if type(op) is ls.NUFFT:
                transforms.append(
                    (
                        op.asked,
                        op.psf_tolerance,
                        op.psf_upsampling,
                        op.compress,
                        str(op.storage),
                    )
                )
        attrs = (versions, tuple(transforms))
    elif isinstance(problem, PeriodicPoisson):
        g = problem.gradient
        tensors = (problem.mean, problem.mask)
        attrs = (g.ishape, g.axes, g.scales)
    else:
        tensors = (problem.active, problem.weights)
        attrs = (problem.boundary,)
    if any(t.is_inference() for t in tensors if isinstance(t, torch.Tensor)):
        raise ValueError("solver planning requires versioned weights")
    return (
        attrs,
        tuple((id(t), t._version) for t in tensors if isinstance(t, torch.Tensor)),
    )


@dataclass(frozen=True, eq=False)
class ProblemPlan:
    """A recommendation for one mathematical problem, with optional strict replay."""

    problem: LeastSquares | PeriodicPoisson | ScreenedPoisson = field(repr=False)
    facts: ProblemFacts
    options: SolveOptions
    recommendation: Recommendation
    pinned: bool
    _context: tuple = field(repr=False)

    def override(self, **choices):
        """Replan explicitly changed controls, preserving all other input options."""
        return plan_solve(self.problem, **asdict(replace(self.options, **choices)))

    def candidates(self):
        """Preview legal methods under the request. Return reasons for refusals."""
        if self.pinned:
            return {self.recommendation.method: self.recommendation}
        methods = ("direct", "cg", "lsqr", "lsmr")
        if self.options.method != "auto":
            methods = (self.options.method,)
        choices = {}
        for method in methods:
            try:
                opts = replace(self.options, method=method)
                if method == "direct" and opts.precond == "auto":
                    opts = replace(opts, precond=None)
                choices[method] = _recommend(self.problem, opts)
            except (ValueError, MemoryError) as error:
                choices[method] = str(error)
        return choices

    def pin(self):
        """Require this method, scaling, factor precision and tile partition."""
        return replace(self, pinned=True)

    def solve(self, data=None):
        """Execute, optionally replacing the measured data or the diffusion load."""
        problem = self.problem
        if data is not None:
            if isinstance(problem, ScreenedPoisson):
                problem = replace(problem, load=data)
            else:
                problem = replace(problem, data=data)
        opts = self.options
        if not self.pinned:
            return solve(problem, **asdict(opts))
        if self._context != _context(problem):
            raise RuntimeError("pinned solver inputs, CPU threads or budget changed")
        expected = self.recommendation
        opts = replace(
            opts,
            method=expected.method,
            precond=expected.preconditioner,
            precision=expected.precision or "auto",
        )
        # Automatic Cartesian plans may have a single primal and a
        # separate double adjoint. Pin the primal without a wider retry.
        result = _dispatch(problem, locked=True, **asdict(opts))
        _check(
            expected,
            result,
            result.result.method,
            zero=not getattr(result.result, "initial_normal_residual", 1),
        )
        return result


def _check(expected, actual, method, *, zero=False):
    if (
        method != expected.method
        or actual.preconditioner != expected.preconditioner
        or (
            not zero
            and (actual.precision, actual.tile, actual.adjoint_tile)
            != (expected.precision, expected.tile, expected.adjoint_tile)
        )
    ):
        raise RuntimeError("pinned solver choice or partition is unavailable")


def _context(problem):
    data = problem.load if isinstance(problem, ScreenedPoisson) else problem.data
    return (
        torch.get_num_threads(),
        _stream.given_budget(),
        data.dtype,
        data.device,
        data.shape,
        data.stride(),
        _revision(problem),
    )


def plan_solve(problem, **options) -> ProblemPlan:
    """Recommend a CPU method without solving for the image.

    Accepts the same problems and keyword controls as solve(). Runs the
    same admission, workspace and preconditioner setup checks. Setup may
    apply the operator, factor local blocks or check gauge compatibility.
    A recommendation is conditional on numerical checks during execution.
    plan.solve() keeps the requested controls. plan.pin().solve() requires
    the recommended choices and partition on replay. plan.override(...)
    explicitly revises the request. This interface cannot reinterpret a
    finite trace, custom objective or nonlinear model as a linear solve.
    """
    settings = SolveOptions(**options)
    proposal = _recommend(problem, settings)
    facts = _facts(problem, settings.implicit)
    if proposal.method == "direct":
        facts = replace(facts, separation=proposal.reason)
    return ProblemPlan(
        problem,
        facts,
        settings,
        proposal,
        False,
        _context(problem),
    )
