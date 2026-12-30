"""Measure complete mr.solve policies under a common solver-array budget."""

import math
import random
from dataclasses import dataclass, field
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
from ._tune_least_squares import _pick, _versions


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
class SolvePlan:
    """Measured policy for new data with a fixed CPU encoding."""

    selected: SolveTrial
    trials: tuple[SolveTrial, ...]
    reason: str
    sample_indices: tuple[int, ...]
    tuning_ns: int
    settings: _Settings
    _encoding: LinearOperator = field(repr=False)
    _versions: tuple = field(repr=False)
    _bindings: tuple = field(repr=False)
    _threads: int
    _outer_budget: int | None

    def break_even_solves(self) -> int | None:
        """Estimate payback assuming the measured acquisition mix repeats."""
        baseline = self.trials[0]
        if baseline.rejection is not None:
            return None
        gain = sum(baseline.times_ns) - sum(self.selected.times_ns)
        if gain <= 0:
            return None
        return (self.tuning_ns * len(self.sample_indices) + gain - 1) // gain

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
    return SolveSample(
        r.method, out.precision, r.iterations, out.peak_planned_bytes, relative
    )


def tune_solve(
    problem: LeastSquares,
    *,
    samples=(),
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
    and Jacobi-scaled Krylov methods under one solver-array budget. With
    an image cotangent, measure the data VJP too and exclude scaling and
    single factors. Each replay redoes setup and checks convergence.
    For fixed direct NUFFT or non-Cartesian SENSE, try_toeplitz adds
    a full-precision convolution CG trial with direct residual checks.
    Its operator storage falls outside the solver-array budget.
    """
    if not isinstance(problem, LeastSquares):
        raise TypeError("expected a LeastSquares problem")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 3 <= rounds <= 31:
        raise ValueError("need 3 to 31 timing rounds")
    if not isinstance(samples, list | tuple) or len(samples) >= rounds:
        raise ValueError("supply fewer additional samples than rounds")
    if not isinstance(try_toeplitz, bool):
        raise ValueError("try_toeplitz must be a bool")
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
    choices = [_Choice("auto"), _Choice("direct", "double")]
    if not implicit:
        choices.append(_Choice("direct", "single"))
    for method in ("cg", "lsqr", "lsmr"):
        choices.append(_Choice(method))
        if not implicit:
            choices.append(_Choice(method, precond="jacobi"))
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
                    sample = _sample(settings, a, data[index], choice, cotangent)
                    elapsed = perf_counter_ns() - before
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
    selected, reason = _pick(valid, "auto", check)
    plan = SolvePlan(
        selected,
        trials,
        reason,
        indices,
        perf_counter_ns() - start,
        settings,
        a,
        versions,
        bindings,
        threads,
        outer,
    )
    plan._check()
    return plan
