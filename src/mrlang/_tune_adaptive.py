"""Measure checked solves with reusable, CPU SENSE coefficients."""

import math
from dataclasses import dataclass, field
from statistics import median
from time import perf_counter_ns

import torch

from . import _runtime, _stream
from ._adaptive_cg import (
    AdaptiveSolution,
    _goal,
    _jacobi,
    _passes,
    _power,
    _settings,
    _solve,
    _unsafe,
    adaptive_cg,
)
from ._adaptive_grad import bind, detach
from ._autograd import tracked
from ._linop import FFT, Coils, Diagonal, Sampling, _Compose
from ._operator_precision import PrecisionPlan
from ._precision_solve import LeastSquares
from ._sense_storage import _inputs


@dataclass(frozen=True)
class AdaptiveTrial:
    storage: torch.dtype
    setup_ns: int
    times_ns: tuple[int, ...]
    relative_residual: float
    corrections: int
    retained_bytes: int
    workspace_bytes: int
    precond: str | None = None
    precond_bytes: int = 0


@dataclass(frozen=True, eq=False)
class _Replay:
    encoding: _Compose
    maps: torch.Tensor
    mask: torch.Tensor
    geometry: tuple
    shift: float
    accuracy: float
    image_accuracy: float | None
    iters: int
    prepared: PrecisionPlan
    inverse: Diagonal | None
    damp: float

    def solve(self, data, maps=None):
        full = self.prepared.weights[0].storage == torch.complex64
        policy = "full" if full else "compact"
        if maps is not None and not torch.equal(maps.detach(), self.maps):
            # Optimizer step. Only the policy transfers. Recheck all
            # bounds and rebuild the diagonal and generated coefficients.
            factors = list(self.encoding._factors())
            factors[-1] = Coils(maps, self.mask.shape)
            return adaptive_cg(
                LeastSquares(_Compose(factors, simple=True), data, self.damp),
                accuracy=self.accuracy,
                image_accuracy=self.image_accuracy,
                iters=self.iters,
                implicit=True,
                map_policy=policy,
                precond="jacobi" if self.inverse is not None else None,
            )
        out = _solve(
            self.encoding,
            self.maps,
            self.mask,
            self.shift,
            self.accuracy,
            self.image_accuracy,
            self.iters,
            data=data.detach(),
            geometry=self.geometry,
            prepared=self.prepared,
            map_policy=policy,
            precond=self.inverse,
        )
        if maps is None:
            return out
        return bind(
            out,
            (maps, data, None),
            self.mask,
            self.shift,
            self.accuracy,
            self.image_accuracy,
            self.iters,
            policy,
            self.inverse,
        )


def _sample(replay, data, cotangent):
    if cotangent is None:
        return replay.solve(data)
    # Use private leaves, even when the calibration problem belongs to
    # a larger training graph. Include both map and data pullbacks.
    with torch.enable_grad():
        m = replay.maps.detach().requires_grad_()
        b = data.detach().requires_grad_()
        out = replay.solve(b, m)
        gradients = torch.autograd.grad(out.x, (m, b), cotangent)
        if not all(torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError("nonfinite adaptive derivative")
        return out._replace(x=out.x.detach())


def _valid(value, shape):
    return (
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.dtype == torch.complex64
        and value.layout == torch.strided
        and value.shape == shape
        and bool(torch.isfinite(value).all())
    )


@dataclass(frozen=True, eq=False)
class AdaptivePlan:
    """One immutable snapshot, with evidence for the map-storage choice."""

    selected: AdaptiveTrial
    trials: tuple[AdaptiveTrial, ...]
    reason: str
    reuses: int
    tuning_ns: int
    _threads: int
    _budget: int | None
    _replay: _Replay = field(repr=False)
    implicit: bool
    rejections: tuple[str, ...]

    def solve(
        self, data: torch.Tensor, *, maps: torch.Tensor | None = None
    ) -> AdaptiveSolution:
        """Check the current maps for implicit replay, or the fixed snapshot."""
        if (
            torch.get_num_threads() != self._threads
            or _stream.given_budget() != self._budget
        ):
            raise RuntimeError("retune after changing CPU threads or memory budget")
        shape = self._replay.maps.shape
        if torch._C._are_functorch_transforms_active():
            raise ValueError("adaptive_cg does not support torch.func transforms")
        if self.implicit:
            if not _valid(maps, shape) or not _valid(data, shape):
                raise ValueError(
                    "need finite complex64 CPU maps and data of calibrated shape"
                )
        elif maps is not None or not _valid(data, shape) or tracked(data):
            raise ValueError(
                "need finite fixed complex64 CPU data of the calibrated shape"
            )
        return self._replay.solve(data, maps)


def _select(full, compact, reuses):
    # Pair times from the same round. A change must cover any extra
    # setup and clear the typical absolute deviation of the savings.
    savings = [a - b for a, b in zip(full.times_ns, compact.times_ns, strict=True)]
    if sum(s > 0 for s in savings) * 4 < 3 * len(savings) or sum(savings) <= 0:
        return False
    gain = median(savings)
    noise = median(abs(s - gain) for s in savings)
    extra = max(0, compact.setup_ns - full.setup_ns)
    return (gain - noise) * reuses > extra


def tune_adaptive_cg(
    problem: LeastSquares,
    *,
    reuses: int,
    accuracy: float = 1e-5,
    image_accuracy: float | None = None,
    iters: int = 100,
    rounds: int = 6,
    samples: tuple[torch.Tensor, ...] = (),
    precond: str | None = None,
    cotangent: torch.Tensor | None = None,
) -> AdaptivePlan:
    """Time verified CPU solves on representative data for a fixed encoding.

    Compare full and eligible BF16 coil plans in alternating order after
    warmup. Charge extra setup over reuses expected solves. Keep full
    maps on a noisy tie. Calibration time is reported separately. Snapshot
    the original maps and mask for residual checks on every replay.
    Trial bytes cover generated passes and separately the Jacobi weights.
    Requires native CG and lines. Optional extra measurements in samples
    share the encoding. Each forward/reverse order pair uses the same data.
    If only one policy qualifies, its warmup still verifies convergence
    and times_ns is empty. precond="auto" compares Jacobi with no
    preconditioner. "jacobi" pins it for single-precision corrections.
    Pass a nonzero complex image cotangent to include the implicit map
    and data VJP. Then supply current maps on every plan.solve call.
    Changes to maps require fresh setup and rounding checks on replay.
    """
    if not isinstance(reuses, int) or isinstance(reuses, bool) or reuses < 1:
        raise ValueError("need positive integer reuses")
    if (
        not isinstance(rounds, int)
        or isinstance(rounds, bool)
        or rounds < 4
        or rounds % 2
    ):
        raise ValueError("need an even number of rounds of at least four")
    start = perf_counter_ns()
    if precond not in (None, "auto", "jacobi"):
        raise ValueError("precond must be None, auto or jacobi")
    if cotangent is not None:
        if torch.is_inference_mode_enabled():
            raise ValueError(
                "implicit calibration requires autograd outside inference mode"
            )
        problem, _ = detach(problem)
    maps, mask, data = _inputs(problem)
    if not isinstance(samples, list | tuple) or len(samples) >= rounds // 2:
        raise ValueError("need a pair of rounds for each calibration acquisition")
    if any(not _valid(b, data.shape) or tracked(b) for b in samples):
        raise ValueError("need finite fixed complex64 CPU samples matching data")
    acquisitions = (data, *samples)
    if cotangent is not None:
        if (
            not isinstance(cotangent, torch.Tensor)
            or cotangent.device.type != "cpu"
            or cotangent.dtype not in (torch.complex64, torch.complex128)
            or cotangent.layout != torch.strided
            or cotangent.shape != mask.shape
            or tracked(cotangent)
            or not torch.isfinite(cotangent).all()
            or not cotangent.any()
        ):
            raise ValueError("need a fixed finite nonzero complex CPU image cotangent")
        cotangent = cotangent.cdouble()
    shift = _settings(problem, accuracy, image_accuracy, iters)
    if _runtime.cpu_lines() is None or _runtime.solver_library("cpu") is None:
        raise RuntimeError("need generated CPU passes and native CG")
    maps = maps.clone(memory_format=torch.contiguous_format)
    geometry = _power(maps)
    _, magnitude, peak = geometry
    upper = magnitude + shift
    if _unsafe(upper, shift):
        raise ValueError("unsafe single precision, use adaptive_cg for double fallback")
    goal = _goal(accuracy, image_accuracy, shift, upper)
    budget = shift * math.sqrt(goal) / 2
    factors = problem.encoding._factors()
    pinned = factors[-1]._asked
    copies = [FFT(maps.shape, (1, 2)), Coils(maps, mask.shape)]
    if len(factors) == 3:
        copies.insert(0, Sampling(mask, maps.shape))
    encoding = _Compose(copies, simple=True)
    records, setups, stats = {}, {}, {}
    rejected = []
    reason = "explicit full storage" if pinned else "no eligible BF16 plan"
    choices = (None, "jacobi") if precond == "auto" else (precond,)

    def prepare(full, mode):
        before = perf_counter_ns()
        plan = _passes(encoding, budget, maps, peak, full=full)
        inverse = _jacobi(geometry[0], mask, shift) if mode else None
        elapsed = perf_counter_ns() - before
        return (
            _Replay(
                encoding,
                maps,
                mask,
                geometry,
                shift,
                accuracy,
                image_accuracy,
                iters,
                plan,
                inverse,
                problem.damp,
            ),
            elapsed,
        )

    for full in (True,) if pinned else (True, False):
        for mode in choices:
            replay, elapsed = prepare(full, mode)
            dtype = replay.prepared.weights[0].storage
            if not full and dtype == torch.complex64:
                break
            key = dtype, mode
            try:
                warm = _sample(replay, data, cotangent)
            except FloatingPointError as error:
                rejected.append(f"{dtype} {mode}: {error}")
                continue
            if not warm.corrections:
                raise ValueError("need a nonzero calibration right side")
            records[key] = replay
            setups[key] = elapsed
            stats[key] = (warm.relative_residual, len(warm.corrections))
            del warm
    if not records:
        raise FloatingPointError("no verified calibration: " + ", ".join(rejected))
    # Cold library startup would systematically penalize the first
    # candidate. Repeat setup in reverse order and charge the faster
    # observation for each. Calibration time includes both constructions.
    if len(records) > 1:
        for key in reversed(records):
            probe, elapsed = prepare(key[0] == torch.complex64, key[1])
            setups[key] = min(setups[key], elapsed)
            del probe
    times = {key: [] for key in records}
    # With one eligible policy there is no timing decision to make.
    timed = len(records) > 1
    for i in range(rounds if timed else len(samples)):
        index = (i // 2) % len(acquisitions) if timed else i + 1
        keys = list(records)
        offset = (i // 2) % len(keys) if len(keys) > 2 else 0
        order = keys[offset:] + keys[:offset]
        for key in reversed(order) if i % 2 else order:
            before = perf_counter_ns()
            try:
                out = _sample(records[key], acquisitions[index], cotangent)
            except FloatingPointError as error:
                rejected.append(f"{key} sample {index}: {error}")
                del records[key]
                if not records:
                    raise FloatingPointError(
                        "no verified calibration: " + ", ".join(rejected)
                    ) from error
                continue
            if timed:
                times[key].append(perf_counter_ns() - before)
            if not out.corrections:
                raise ValueError("need a nonzero calibration right side")
            residual, count = stats[key]
            stats[key] = (
                max(residual, out.relative_residual),
                max(count, len(out.corrections)),
            )
            del out
    trials = tuple(
        AdaptiveTrial(
            key[0],
            setups[key],
            tuple(times[key]),
            *stats[key],
            record.prepared.retained_bytes,
            record.prepared.workspace_bytes,
            key[1],
            record.inverse.weights.nbytes if record.inverse is not None else 0,
        )
        for key, record in records.items()
    )
    selected = trials[0]
    if len(trials) > 1:
        winners = [t for t in trials[1:] if _select(trials[0], t, reuses)]
        if winners:
            selected = min(
                winners, key=lambda t: median(t.times_ns) * reuses + t.setup_ns
            )
            reason = "paired savings cover setup and timing variation"
        else:
            reason = "no consistent savings after setup"
    elif rejected:
        reason = "only verified policy"
    return AdaptivePlan(
        selected,
        trials,
        reason,
        reuses,
        perf_counter_ns() - start,
        torch.get_num_threads(),
        _stream.given_budget(),
        records[selected.storage, selected.precond],
        cotangent is not None,
        tuple(rejected),
    )
