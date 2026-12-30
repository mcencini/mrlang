"""Measure checked solves with reusable, fixed CPU SENSE coefficients."""

import math
from dataclasses import dataclass, field
from statistics import median
from time import perf_counter_ns

import torch

from . import _runtime, _stream
from ._adaptive_cg import (
    AdaptiveSolution,
    _goal,
    _passes,
    _power,
    _settings,
    _solve,
    _unsafe,
)
from ._autograd import tracked
from ._linop import FFT, Coils, Sampling, _Compose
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

    def solve(self, data):
        return _solve(
            self.encoding,
            self.maps,
            self.mask,
            self.shift,
            self.accuracy,
            self.image_accuracy,
            self.iters,
            data=data,
            geometry=self.geometry,
            prepared=self.prepared,
            map_policy=(
                "full"
                if self.prepared.weights[0].storage == torch.complex64
                else "compact"
            ),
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

    def solve(self, data: torch.Tensor) -> AdaptiveSolution:
        """Check each new reconstruction against the original snapshot."""
        if (
            torch.get_num_threads() != self._threads
            or _stream.given_budget() != self._budget
        ):
            raise RuntimeError("retune after changing CPU threads or memory budget")
        if (
            not isinstance(data, torch.Tensor)
            or data.device.type != "cpu"
            or data.dtype != torch.complex64
            or data.layout != torch.strided
            or data.shape != self._replay.maps.shape
            or tracked(data)
            or torch._C._are_functorch_transforms_active()
            or not torch.isfinite(data).all()
        ):
            raise ValueError(
                "need finite fixed complex64 CPU data of the calibrated shape"
            )
        return self._replay.solve(data)


def _select(full, compact, reuses):
    # Pair times from the same round. A compact win must cover any extra
    # setup and clear the typical absolute deviation of the savings.
    savings = [a - b for a, b in zip(full.times_ns, compact.times_ns, strict=True)]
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
) -> AdaptivePlan:
    """Time verified CPU solves on representative data for a fixed encoding.

    Compare full and eligible BF16 coil plans in alternating order after
    warmup. Charge extra setup over reuses expected solves. Keep full
    maps on a noisy tie. Calibration time is reported separately. Snapshot
    the original maps and mask for residual checks on every replay.
    Trial bytes cover generated passes only. Requires native CG and lines.
    If only one policy qualifies, its warmup still verifies convergence
    and times_ns is empty.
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
    maps, mask, data = _inputs(problem)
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
    reason = "explicit full storage" if pinned else "no eligible BF16 plan"
    for full in (True,) if pinned else (True, False):
        before = perf_counter_ns()
        plan = _passes(encoding, budget, maps, peak, full=full)
        elapsed = perf_counter_ns() - before
        dtype = plan.weights[0].storage
        if dtype in records:
            break
        replay = _Replay(
            encoding, maps, mask, geometry, shift, accuracy, image_accuracy, iters, plan
        )
        try:
            warm = replay.solve(data)
        except FloatingPointError:
            if full:
                raise
            reason = "BF16 missed the original target"
            break
        if not warm.corrections:
            raise ValueError("need a nonzero calibration right side")
        records[dtype] = replay
        setups[dtype] = elapsed
        stats[dtype] = (warm.relative_residual, len(warm.corrections))
        del warm
    # Cold library startup would systematically penalize the first
    # candidate. Repeat setup in reverse order and charge the faster
    # observation for each. Calibration time includes both constructions.
    if len(records) == 2:
        for key in reversed(records):
            before = perf_counter_ns()
            probe = _passes(encoding, budget, maps, peak, full=key == torch.complex64)
            setups[key] = min(setups[key], perf_counter_ns() - before)
            del probe
    times = {key: [] for key in records}
    # With one eligible policy there is no timing decision to make.
    for i in range(rounds if len(records) > 1 else 0):
        for key in reversed(records) if i % 2 else records:
            before = perf_counter_ns()
            records[key].solve(data)
            times[key].append(perf_counter_ns() - before)
    trials = tuple(
        AdaptiveTrial(
            key,
            setups[key],
            tuple(times[key]),
            *stats[key],
            record.prepared.retained_bytes,
            record.prepared.workspace_bytes,
        )
        for key, record in records.items()
    )
    selected = trials[0]
    if len(trials) == 2:
        if _select(*trials, reuses):
            selected = trials[1]
            reason = "BF16 paired savings cover setup and timing variation"
        else:
            reason = "no consistent BF16 savings after setup"
    return AdaptivePlan(
        selected,
        trials,
        reason,
        reuses,
        perf_counter_ns() - start,
        torch.get_num_threads(),
        _stream.given_budget(),
        records[selected.storage],
    )
