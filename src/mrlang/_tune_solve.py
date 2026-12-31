"""Measure complete mr.solve policies under a common solver-array budget."""

import json
import math
import random
from dataclasses import asdict, dataclass, field
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple

import torch

from . import _least_squares as ls
from . import _origin, _stream
from ._autograd import tracked
from ._linop import Coils, LinearOperator, _Compose
from ._nufft import NUFFT
from ._precision_solve import Decision, LeastSquares, _budget, solve
from ._solve_cost import Estimate, price
from ._tune_least_squares import _integer, _pick, _signature, _versions


class _Choice(NamedTuple):
    method: str
    precision: str = "auto"
    precond: str | None = None
    toeplitz: bool = False


class SolveSample(NamedTuple):
    method: str
    precision: str | None
    iterations: int
    peak_planned_bytes: int
    relative_residual: float
    relative_image_error: float | None = None


@dataclass(frozen=True)
class SolveTrial:
    method: str
    precision: str
    precond: str | None
    check: int
    times_ns: tuple[int, ...]
    samples: tuple[SolveSample, ...]
    rejection: str | None
    toeplitz: bool = False

    @property
    def peak_planned_bytes(self):
        return max((s.peak_planned_bytes for s in self.samples), default=0)

    @property
    def relative_residuals(self):
        return tuple(s.relative_residual for s in self.samples)

    @property
    def median_ns(self):
        return None if self.rejection else median(self.times_ns)


# Retain the original weight counters, including unscaled NUFFT weights.
@_origin.noted
def _convolution(a):
    # Clone the direction twice to drop derived caches without applying
    # the NUFFT normalization a second time to the sample weights.
    parts = a._factors()
    if (
        type(a) not in (NUFFT, _Compose)
        or tuple(map(type, parts)) not in ((NUFFT,), (NUFFT, Coils))
        or parts[0].adjoint
        or parts[0].toeplitz
    ):
        raise ValueError("Toeplitz trial needs direct forward NUFFT or SENSE")
    transform = parts[0]._turned()._turned()
    transform.asked = transform.toeplitz = True
    if len(parts) == 1:
        return transform
    return _Compose([transform, parts[1]], simple=True)


@dataclass(frozen=True)
class _Settings:
    damp: float
    memory: int | None
    accuracy: float
    iters: int
    check: int
    implicit: bool

    def run(self, a, b, choice):
        if choice.toeplitz:
            a = _convolution(a)
        return solve(
            LeastSquares(a, b, self.damp),
            memory=self.memory,
            accuracy=self.accuracy,
            iters=self.iters,
            check=self.check,
            implicit=self.implicit,
            method=choice.method,
            precision=choice.precision,
            precond=choice.precond,
        )


@dataclass(frozen=True, eq=False)
class SolvePolicy:
    """A numerical policy bound to one fixed CPU encoding."""

    selected: _Choice | SolveTrial
    settings: _Settings
    _encoding: LinearOperator = field(repr=False)
    _versions: tuple = field(repr=False)
    _bindings: tuple = field(repr=False)
    _threads: int
    _outer_budget: int | None

    def _check(self):
        if (
            self._threads != torch.get_num_threads()
            or self._outer_budget != _stream.given_budget()
        ):
            raise RuntimeError("retune after changing CPU threads or memory budget")
        ls._check_bindings(self._encoding, self._bindings)
        if self._versions != _versions(self._encoding):
            raise RuntimeError("retune after changing encoding weights")

    def solve(self, data: torch.Tensor) -> Decision:
        """Reapply the selected policy, including all original equation checks."""
        self._check()
        return self.settings.run(self._encoding, data, self.selected)

    def export(self) -> dict:
        """Pin one observed numerical choice for JSON replay without timing."""
        self._check()
        choice = self.selected
        if isinstance(choice, SolveTrial):
            outcomes = {(s.method, s.precision) for s in choice.samples}
            if len(outcomes) != 1:
                raise ValueError("cannot pin a data-dependent method or precision")
            method, precision = outcomes.pop()
            choice = _Choice(
                method, precision or "auto", choice.precond, choice.toeplitz
            )
        _validate_choice(choice, self.settings.implicit)
        signature = _encoding_signature(self._encoding)
        self._check()
        return dict(
            version=1,
            device="cpu",
            threads=self._threads,
            budget=self._outer_budget,
            encoding=signature,
            choice=choice._asdict(),
            settings=asdict(self.settings),
        )


@dataclass(frozen=True, eq=False)
class SolvePlan(SolvePolicy):
    """Measured policy for new data with a fixed CPU encoding."""

    selected: SolveTrial
    trials: tuple[SolveTrial, ...]
    reason: str
    sample_indices: tuple[int, ...]
    tuning_ns: int
    max_image_error: float | None = None

    def for_workload(self, uses, *, budget, measure, risk="mean"):
        """Return a replay policy and cost breakdown for a deployment.

        Call measure(policy) once per numerically eligible CPU trial.
        Supply SolveCosts from the target environment or None to exclude
        an unmeasured trial. Budget is the total measured peak allowance,
        distinct from the solver-array cap. Calibration is already paid.
        Use risk="worst" to price every call at its slowest observed sample.
        This empirical selection cannot enforce a process memory limit.
        """
        best, rows = price(self, uses, budget, measure, risk=risk)
        return WorkloadPlan(
            best.trial,
            self.settings,
            self._encoding,
            self._versions,
            self._bindings,
            self._threads,
            self._outer_budget,
            best,
            rows,
            self.tuning_ns,
            uses,
            budget,
            risk,
        )

    def break_even_solves(self) -> int | None:
        """Estimate payback assuming the measured acquisition mix repeats."""
        baseline = self.trials[0]
        if baseline.rejection is not None:
            return None
        gain = sum(baseline.times_ns) - sum(self.selected.times_ns)
        if gain <= 0:
            return None
        return (self.tuning_ns * len(self.sample_indices) + gain - 1) // gain


@dataclass(frozen=True, eq=False)
class WorkloadPlan(SolvePolicy):
    estimate: Estimate
    estimates: tuple[Estimate, ...]
    tuning_ns: int
    uses: int
    budget: int
    risk: str


def _encoding_signature(a):
    # Keep the least-squares signature for factors and compact tensor
    # contents. The convolution route also reads these transform settings.
    transforms = [
        (f.psf_tolerance, f.psf_upsampling, f.compress, str(f.storage))
        for f in a._factors()
        if type(f) is NUFFT
    ]
    return json.dumps([json.loads(_signature(a)), transforms], allow_nan=False)


def _validate_choice(choice, implicit):
    method, precision, precond, convolution = choice
    if (
        not isinstance(implicit, bool)
        or method not in ("direct", "cg", "lsqr", "lsmr")
        or precision not in ("auto", "single", "double")
        or (method != "direct" and precision != "auto")
        or (implicit and precision == "single")
        or precond not in (None, "jacobi", "field_split", "schur", "circulant")
        or (precond in ("field_split", "schur") and method != "cg")
        or (precond and (implicit or method == "direct"))
        or not isinstance(convolution, bool)
        or (convolution and (method != "cg" or precond))
    ):
        raise ValueError("unsupported pinned solver choice")


def load_solve_plan(encoding: LinearOperator, policy: dict) -> SolvePolicy:
    """Bind an exported tune_solve choice on CPU without benchmarking.

    Validate the schema, fixed encoding and context here. Replay rechecks
    numerical eligibility, workspace and convergence on each new input.
    """
    if not isinstance(encoding, LinearOperator):
        raise TypeError("expected a linear encoding")
    if (
        not isinstance(policy, dict)
        or set(policy)
        != {"version", "device", "threads", "budget", "encoding", "choice", "settings"}
        or not _integer(policy["version"])
        or policy["version"] != 1
        or policy["device"] != "cpu"
        or not _integer(policy["threads"])
        or (policy["budget"] is not None and not _integer(policy["budget"]))
        or not isinstance(policy["choice"], dict)
        or set(policy["choice"]) != set(_Choice._fields)
        or not isinstance(policy["settings"], dict)
        or set(policy["settings"]) != set(_Settings.__annotations__)
    ):
        raise ValueError("unknown solve policy version, device or fields")
    settings = _Settings(**policy["settings"])
    choice = _Choice(**policy["choice"])
    ls._settings(
        settings.damp,
        settings.accuracy,
        settings.iters,
        settings.check,
        settings.memory,
        True,
        settings.implicit,
    )
    if not settings.damp:
        raise ValueError("need positive damping")
    _validate_choice(choice, settings.implicit)
    # Validate shape and fixed, paired factor support without allocating
    # a data array or invoking a trial solve.
    b = torch.empty((), device="cpu", dtype=torch.complex64).expand(encoding.oshape)
    ls._validate(encoding, b, False)
    versions = _versions(encoding)
    if versions is None:
        raise ValueError("replay requires versioned encoding weights")
    plan = SolvePolicy(
        choice,
        settings,
        encoding,
        versions,
        ls._bindings(encoding),
        policy["threads"],
        policy["budget"],
    )
    plan._check()
    if _budget(settings.memory) != settings.memory:
        raise ValueError("incompatible solver memory allowance")
    if _encoding_signature(encoding) != policy["encoding"]:
        raise ValueError("encoding differs from exported policy")
    if choice.toeplitz:
        _convolution(encoding)
    plan._check()
    return plan


def _sample(settings, a, b, choice, cotangent):
    # Time the actual public data derivative, including its replay budget.
    if cotangent is not None:
        b = b.detach().requires_grad_()
    out = settings.run(a, b, choice)
    if cotangent is not None:
        (gradient,) = torch.autograd.grad(out.x, b, cotangent)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("nonfinite data derivative")
    r = out.result
    if not r.initial_normal_residual:
        raise ValueError("stationary calibration data")
    relative = r.normal_residual / r.initial_normal_residual
    if not r.converged or not math.isfinite(relative) or relative > settings.accuracy:
        raise FloatingPointError("missed original normal residual")
    sample = SolveSample(
        r.method, out.precision, r.iterations, out.peak_planned_bytes, relative
    )
    return sample, out.x.detach()


def _references(images, limit, shape, count):
    if images is None and limit is None:
        return None
    if type(limit) not in (int, float) or not 0 < limit < 1:
        raise ValueError("need max_image_error between zero and one")
    if not isinstance(images, tuple | list) or len(images) != count:
        raise ValueError(
            "need one reference image per acquisition, including the first"
        )
    checks = []
    for image in images:
        if (
            not isinstance(image, torch.Tensor)
            or image.device.type != "cpu"
            or image.dtype not in (torch.complex64, torch.complex128)
            or image.layout != torch.strided
            or image.shape != shape
            or tracked(image)
        ):
            raise ValueError(
                "need fixed complex CPU reference images of encoding input shape"
            )
        norm = torch.linalg.vector_norm(image, dtype=torch.complex128).item()
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("need finite nonzero reference images")
        checks.append((image, norm))
    return checks


def _check_image(x, reference, limit):
    image, norm = reference
    error = torch.dist(x, image.cdouble()).item() / norm
    if not math.isfinite(error) or error > limit:
        raise FloatingPointError(f"relative image error {error:g} exceeds {limit:g}")
    return error


def tune_solve(
    problem: LeastSquares,
    *,
    samples=(),
    method: str = "auto",
    references: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    max_image_error: float | None = None,
    memory: int | str | None = None,
    accuracy: float = 1e-5,
    iters: int = 100,
    check: int = 5,
    rounds: int = 5,
    cotangent: torch.Tensor | None = None,
    try_toeplitz: bool = False,
) -> SolvePlan:
    """Calibrate mr.solve on fixed CPU data and optional extra acquisitions.

    Compare structural auto with direct factor precisions and unscaled
    and Jacobi-scaled Krylov methods under one solver-array budget.
    For sampled Cartesian field mixtures also compare independent
    and Schur field splits with CG. With an image cotangent, measure the
    data VJP too and exclude scaling and single factors.
    Each replay redoes setup and checks convergence.
    For fixed direct NUFFT or non-Cartesian SENSE, try_toeplitz adds
    a full-precision convolution CG trial with direct residual checks.
    Eligible scalar images also compare circulant scaling for each
    permitted Krylov method without implicit derivatives.
    Its operator storage falls outside the solver-array budget.

    Pin method to calibrate only compatible choices. Optional references
    must solve the same damped problem, one per acquisition starting with
    problem.data. Filter trials by relative image error outside timing.
    This checks the calibration data only. Replay checks the original
    equation, with no reference image required.
    """
    if not isinstance(problem, LeastSquares):
        raise TypeError("expected a LeastSquares problem")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 3 <= rounds <= 31:
        raise ValueError("need 3 to 31 timing rounds")
    if not isinstance(samples, list | tuple) or len(samples) >= rounds:
        raise ValueError("supply fewer additional samples than rounds")
    if not isinstance(try_toeplitz, bool):
        raise ValueError("try_toeplitz must be a bool")
    if method not in ("auto", "direct", "cg", "lsqr", "lsmr"):
        raise ValueError("expected auto, direct, cg, lsqr or lsmr")
    if try_toeplitz and method not in ("auto", "cg"):
        raise ValueError("Toeplitz trials require auto or cg")
    start = perf_counter_ns()
    implicit = cotangent is not None
    a = problem.encoding
    ls._settings(problem.damp, accuracy, iters, check, None, True, implicit)
    if not problem.damp:
        raise ValueError("need positive damping")
    data = (problem.data, *samples)
    for b in data:
        ls._validate(a, b, False)
        if not torch.isfinite(b).all():
            raise ValueError("need finite representative data")
    checks = _references(references, max_image_error, a.ishape, len(data))
    if implicit and (
        not isinstance(cotangent, torch.Tensor)
        or cotangent.device.type != "cpu"
        or cotangent.dtype != torch.complex64
        or cotangent.layout != torch.strided
        or cotangent.shape != a.ishape
        or tracked(cotangent)
        or not torch.isfinite(cotangent).all()
        or not cotangent.any()
        or torch.is_inference_mode_enabled()
    ):
        raise ValueError(
            "need a fixed finite nonzero CPU image cotangent outside inference mode"
        )
    settings = _Settings(
        problem.damp, _budget(memory), accuracy, iters, check, implicit
    )
    versions, bindings = _versions(a), ls._bindings(a)
    if versions is None:
        raise ValueError("tuning requires versioned encoding weights")
    threads, outer = torch.get_num_threads(), _stream.given_budget()
    choices = [_Choice(method)]
    if method in ("auto", "direct"):
        choices.append(_Choice("direct", "double"))
        if not implicit:
            choices.append(_Choice("direct", "single"))
    from . import _circulant_solve

    for krylov in ("cg", "lsqr", "lsmr"):
        if method == "auto":
            choices.append(_Choice(krylov))
        if not implicit and method in ("auto", krylov):
            if _circulant_solve.eligible(a):
                choices.append(_Choice(krylov, precond="circulant"))
            else:
                choices.append(_Choice(krylov, precond="jacobi"))
    if not implicit and method in ("auto", "cg"):
        from ._field_split import eligible

        if eligible(a):
            choices.extend(_Choice("cg", precond=p) for p in ("field_split", "schur"))
    if try_toeplitz:
        choices.append(_Choice("cg", toeplitz=True))
    indices = tuple(i % len(data) for i in range(rounds))
    rows = {c: [] for c in choices}
    rejected = {}
    rng = random.Random(259)
    # A warmup and then the same acquisitions for every surviving policy.
    for turn, index in enumerate((0, *indices)):
        order = [c for c in choices if c not in rejected]
        rng.shuffle(order)
        for choice in order:
            try:
                with torch.set_grad_enabled(implicit):
                    before = perf_counter_ns()
                    sample, image = _sample(settings, a, data[index], choice, cotangent)
                    elapsed = perf_counter_ns() - before
                    try:
                        if checks is not None:
                            error = _check_image(image, checks[index], max_image_error)
                            sample = sample._replace(relative_image_error=error)
                    finally:
                        # Release the solution before the next solve, even on refusal.
                        del image
            except (FloatingPointError, MemoryError, ValueError) as error:
                rejected[choice] = f"sample {index}: {error}"
                continue
            if turn:
                rows[choice].append((elapsed, sample))
    trials = tuple(
        SolveTrial(
            choice.method,
            choice.precision,
            choice.precond,
            check,
            tuple(t for t, _ in values),
            tuple(sample for _, sample in values),
            rejected.get(choice),
            choice.toeplitz,
        )
        for choice, values in rows.items()
    )
    valid = [trial for trial in trials if trial.rejection is None]
    if not valid:
        raise RuntimeError(f"no eligible converged solve: {rejected}")
    # Several candidates can share a pinned method. Only the original
    # unmodified choice may serve as the baseline for paired timing.
    if trials[0].rejection is not None:
        selected = min(valid, key=lambda t: t.median_ns)
        reason = "lowest median after baseline failed"
    else:
        selected, reason = _pick(valid, method, check)
    plan = SolvePlan(
        selected,
        settings,
        a,
        versions,
        bindings,
        threads,
        outer,
        trials,
        reason,
        indices,
        perf_counter_ns() - start,
        max_image_error,
    )
    plan._check()
    return plan
