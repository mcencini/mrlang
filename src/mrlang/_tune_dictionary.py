"""Opt-in CPU dictionary selection for a representative matching workload."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from time import perf_counter_ns

import torch

from ._autograd import tracked
from ._compact_dictionary import CompactDictionary, _CompiledDictionary
from ._dictionary import Dictionary
from ._equation import LONG, ROWS, Unreadable
from ._refined_dictionary import RefinedDictionary
from ._runtime import formula_library


@dataclass(frozen=True)
class DictionaryTrial:
    method: str
    retained_bytes: int
    first_ns: int
    match_ns: int
    project_ns: int
    warm_rounds: int
    changed_fraction: float | None
    value_rmse: float | None

    def cost(self, matches, projections):
        """One setup and first use of each requested operation, then warm calls."""
        return (
            self.first_ns
            + max(0, matches - 1) * self.match_ns
            + max(0, projections - 1) * self.project_ns
        )


@dataclass(frozen=True)
class DictionaryPlan:
    """A prepared dictionary, its winning trial and the evidence for the choice."""

    dictionary: Dictionary | CompactDictionary | _CompiledDictionary = field(repr=False)
    chosen: DictionaryTrial
    trials: tuple[DictionaryTrial, ...]
    rejected: dict[str, str]
    tuning_ns: int


def retained_bytes(d):
    """Unique CPU tensor storage after match and/or in-place projection."""
    if isinstance(d, CompactDictionary):
        tensors = [d._codes, d._over, d.values, d._length, d._reach, d._order]
        if isinstance(d, RefinedDictionary):
            tensors.append(d._atoms)
    else:
        tensors = [getattr(d, "atoms", None), d._unit, d._over, d.values]
        for along in (d._matched, d._projected_by):
            for table in along._tables:
                tensors.extend(table.of())
                for value in table._held.values():
                    tensors.append(value[0] if isinstance(value, tuple) else value)
    return sum(
        {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in tensors
            if t is not None
        }.values()
    )


def _compact_bytes(atoms, values):
    return atoms.nbytes // 2 + 4 * len(atoms) + (0 if values is None else values.nbytes)


def _compact_sizes(atoms, values):
    n, k = atoms.shape
    base = _compact_bytes(atoms, values)
    short = k <= CompactDictionary._short
    if (
        short
        and n <= CompactDictionary._rows
        and atoms.is_complex()
        and hasattr(formula_library("cpu"), "mrlang_cpu_formula_nearest_dense")
    ):
        base += 4 * n
    yield "compact", base
    if not short and n <= ROWS:
        # Long signals have no direct short-vector scorer. Consider the
        # shared formula program when the decoded directions can fit.
        yield "compiled", base + atoms.nbytes // 2
    if short and n > CompactDictionary._rows:
        groups = (n + 63) // 64
        yield "ordered", base + 4 * n + 8 * groups
        yield "regrouped", base + 8 * n + 12 * groups


def _build(name, atoms, values):
    if name == "ordinary":
        return Dictionary(atoms, values)
    if name == "compiled":
        return CompactDictionary(atoms, values).compile()
    if name == "refined":
        return RefinedDictionary(atoms, values)
    return CompactDictionary(
        atoms,
        values,
        native=True,
        ordered=name == "ordered",
        regroup=name == "regrouped",
    )


class _Reference(CompactDictionary):
    """Reuse the packed exhaustive scorer, decoding original rows directly."""

    def __init__(self, atoms):
        self._source = atoms
        self._k = atoms.shape[1]
        self._complex = atoms.is_complex()
        self._smallest = math.inf

    def __len__(self):
        return len(self._source)

    def _decode(self, where):
        # Match Dictionary's private normalization and the subsequent
        # conversion to the signal precision in _Directions._best.
        rows = self._source[where].to(
            torch.complex128 if self._complex else torch.float64
        )
        norm = torch.linalg.vector_norm(rows, dim=1, keepdim=True)
        self._smallest = min(self._smallest, float(norm.min()))
        if not self._smallest:
            raise ValueError(
                f"atom {where.start + int(norm.argmin())} is zero or not finite"
            )
        return rows.div_(norm).to(self._source.dtype)

    def labels(self, x, axis):
        x, axis = self._taken(x, axis)
        outer = math.prod(x.shape[:axis])
        inner = math.prod(x.shape[axis + 1 :])
        signals = x.resolve_neg().view(outer, self._k, inner)
        index = x.new_empty((*x.shape[:axis], *x.shape[axis + 1 :]), dtype=torch.int32)
        # Ordinary calibration also checks its scale and projection for
        # overflow. Only bypass them when even 4*K component products
        # times the largest reciprocal norm are safely representable.
        bound = math.sqrt(torch.finfo(torch.float32).max)
        for start in range(0, outer * inner, 1024):
            stop = min(start + 1024, outer * inner)
            ids = torch.arange(start, stop, device=x.device)
            s = signals[ids // inner, :, ids % inner]
            if float(s.abs().max()) > bound / (8 * self._k):
                return None
            at = self._nearest(s)
            if self._smallest < 1 / bound:
                return None
            index.view(-1)[start:stop].copy_(at)
        return index


def _reference_labels(atoms, example, axis):
    # Short tables can lower to scalar arithmetic rather than NEAREST.
    # Preserve the ordinary path there and on older libraries.
    if (
        not LONG <= len(atoms) <= ROWS
        or not atoms.is_contiguous()
        or atoms.shape[1] > 64
    ):
        return None
    lib = formula_library("cpu")
    if not hasattr(lib, "mrlang_cpu_formula_nearest") or not hasattr(
        lib, "mrlang_cpu_formula_group"
    ):
        return None
    return _Reference(atoms).labels(example, axis)


def _finite(t):
    # Bound validation temporaries too. Do not copy a strided caller
    # input just to flatten it for this check.
    tile = 1 << 16
    if t.numel() <= tile or not t.is_contiguous():
        return bool(torch.isfinite(t).all())
    flat = t.view(-1)
    return all(
        torch.isfinite(flat[i : i + tile]).all() for i in range(0, t.numel(), tile)
    )


def _trial(name, atoms, values, x, axis, matches, projections, compare):
    # The caller owns x. Restoring a fresh projection input is outside timing.
    y = x.clone() if projections else None
    start = perf_counter_ns()
    d = _build(name, atoms, values)
    if name in ("ordered", "regrouped") and d._reach is None:
        raise NotImplementedError("native index unavailable or decoder check failed")
    fit = d.match(x, axis) if matches else None
    if projections:
        d.project(y, axis)
    first = perf_counter_ns() - start
    if compare and fit is None:
        fit = d.match(x, axis)
    if (fit is not None and not _finite(fit.scale)) or (
        y is not None and not _finite(y)
    ):
        raise ArithmeticError("nonfinite fit or projection")
    return d, None if fit is None else fit.index, first


def _warm(d, x, axis, matches, projections, rounds, remaining):
    if (matches <= 1 and projections <= 1) or remaining <= 0:
        return 0, 0, 0
    y = torch.empty_like(x) if projections > 1 else None
    match, project = [], []
    for turn in range(1, rounds + 1):
        if matches > 1:
            start = perf_counter_ns()
            d.match(x, axis)
            match.append(perf_counter_ns() - start)
        if projections > 1:
            y.copy_(x)
            start = perf_counter_ns()
            d.project(y, axis)
            project.append(perf_counter_ns() - start)
        # Zero is a lower bound for each unmeasured duration. Stop only
        # when even those optimistic medians cannot beat the incumbent.
        if turn * 2 >= rounds and turn < rounds and remaining < math.inf:
            missing = [0] * (rounds - turn)
            floor = max(0, matches - 1) * int(median(match + missing)) + max(
                0, projections - 1
            ) * int(median(project + missing))
            if floor >= remaining:
                break
    return int(median(match or [0])), int(median(project or [0])), turn


def _rmse(values, labels, reference):
    # Accumulate squared parameter errors in bounded voxel tiles.
    square = torch.zeros(values.shape[1], dtype=torch.float64, device=values.device)
    for x, y in zip(
        labels.flatten().split(4096), reference.flatten().split(4096), strict=True
    ):
        diff = values.index_select(0, x).double() - values.index_select(0, y).double()
        square += diff.square().sum(0)
    return float((square / labels.numel()).sqrt().max())


@torch.no_grad()
def tune_dictionary(
    atoms: torch.Tensor,
    example: torch.Tensor,
    values: torch.Tensor | None = None,
    *,
    axis: int = 0,
    matches: int = 1,
    projections: int = 0,
    budget: int | None = None,
    max_label_change: float | None = None,
    max_value_rmse: float | None = None,
    rounds: int = 5,
    try_refined: bool = False,
) -> DictionaryPlan:
    """Select a CPU dictionary for a specified number of matches and projections.

    Return a plan whose dictionary is ready for match, project and InDictionary.
    Supply a representative float32 or complex64 image and fixed atoms.
    By default only ordinary matching is eligible. Supplying max_label_change
    in [0,1] explicitly permits FP16 atom rounding, subject to the fraction of
    labels changed on this image versus ordinary matching. A value of 1 allows
    skipping that comparison when ordinary storage is unavailable. Even zero
    allows scale and projection differences and gives no future accuracy bound.

    For long signals an accuracy limit also admits compiled FP16 rows
    decoded to FP32 once and prepared as ordinary formula tables. The
    trial charges these extra layouts to the same retained budget.

    Alternatively, max_value_rmse explicitly permits rounding if every
    supplied real parameter map stays within this absolute root mean square
    error versus ordinary matching on the example. Both limits apply when
    given together. When ordinary storage cannot fit, supported CPU
    cases compute reference labels from original atom tiles. The rejected
    ordinary dictionary then has no timing trial. Other cases still
    prepare ordinary matching to check the example.

    With try_refined=True and an explicit accuracy limit, also consider
    RefinedDictionary. It borrows the entire underlying storage of fixed,
    versioned atoms and charges it to the retained budget. Keep the source
    unchanged during use and differentiation. Rebuild after writing. Writes
    through external aliases may bypass the mutation check. The refined
    screen has the same example-only quality checks as other compact trials.

    Budget is bytes of retained tensor storage of the selected dictionary for
    these operations and this image layout. Calibration, scratch, outputs and
    any additional tables for later uses such as differentiation are outside it.
    Timing includes construction and first calls, then median warm times for
    the remaining calls. A losing trial can end early when even zero
    durations for all remaining samples cannot change the decision.
    The search cost itself is reported separately.
    """
    begin = perf_counter_ns()
    if not isinstance(try_refined, bool):
        raise TypeError("try_refined must be a bool")
    if try_refined and max_label_change is None and max_value_rmse is None:
        raise ValueError("try_refined requires max_label_change or max_value_rmse")
    for key, count in (
        ("matches", matches),
        ("projections", projections),
        ("rounds", rounds),
    ):
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < (1 if key == "rounds" else 0)
        ):
            raise ValueError(f"invalid {key}")
    if not (matches or projections):
        raise ValueError("need at least one match or projection")
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 0
    ):
        raise ValueError("budget must be nonnegative bytes")
    if max_label_change is not None and (
        isinstance(max_label_change, bool)
        or not isinstance(max_label_change, int | float)
        or not 0 <= max_label_change <= 1
    ):
        raise ValueError("max_label_change must be a fraction in [0,1]")
    for tensor in (atoms, example):
        if (
            tensor.layout != torch.strided
            or tensor.device.type != "cpu"
            or tensor.dtype not in (torch.float32, torch.complex64)
        ):
            raise TypeError("expected strided float32 or complex64 CPU inputs")
        if not tensor.numel() or not _finite(tensor):
            raise ValueError("need nonempty finite inputs")
    if (
        atoms.ndim != 2
        or isinstance(axis, bool)
        or not isinstance(axis, int)
        or not -example.ndim <= axis < example.ndim
        or example.shape[axis] != atoms.shape[1]
    ):
        raise ValueError("expected (rows, K) atoms and K coefficients on example axis")
    if atoms.is_complex() and not example.is_complex():
        raise ValueError("complex atoms need complex images")
    if values is not None and (
        values.device.type != "cpu"
        or values.layout != torch.strided
        or values.ndim != 2
        or len(values) != len(atoms)
        or not values.numel()
    ):
        raise ValueError("need one nonempty CPU values row per atom")

    if max_value_rmse is not None:
        if (
            isinstance(max_value_rmse, bool)
            or not isinstance(max_value_rmse, int | float)
            or not 0 <= max_value_rmse < math.inf
        ):
            raise ValueError("max_value_rmse must be finite and nonnegative")
        if values is None or not values.is_floating_point() or not _finite(values):
            raise ValueError("need finite real parameter values for RMSE")
    cap = math.inf if budget is None else budget
    # Lower bound before the ordinary formula warms its native tables.
    lower = atoms.untyped_storage().nbytes() + atoms.nbytes * 2 + 8 * len(atoms)
    if (
        values is not None
        and values.untyped_storage().data_ptr() != atoms.untyped_storage().data_ptr()
    ):
        lower += values.untyped_storage().nbytes()
    trials, rejected = [], {}
    candidates = [("ordinary", lower)]
    if max_label_change is not None or max_value_rmse is not None:
        candidates.extend(_compact_sizes(atoms, values))
    if try_refined:
        if atoms.is_inference() or tracked(atoms):
            rejected["refined"] = "needs fixed, versioned atoms"
        else:
            # The non-native refined screen has no extra decoder-length
            # table. Its values are copied even if they alias the atoms.
            size = atoms.untyped_storage().nbytes() + _compact_bytes(atoms, values)
            candidates.append(("refined", size))
    compare = max_value_rmse is not None or (
        max_label_change is not None and max_label_change < 1
    )
    reference = None
    best, winner = None, None
    for name, minimum in candidates:
        ordinary = name == "ordinary"
        if minimum > cap:
            if ordinary and compare and any(size <= cap for _, size in candidates[1:]):
                reference = _reference_labels(atoms, example, axis)
                if reference is not None:
                    rejected[name] = (
                        f"needs at least {minimum} retained bytes, tiled reference"
                    )
                    continue
            else:
                rejected[name] = f"needs at least {minimum} retained bytes"
                continue
        try:
            d, labels, first = _trial(
                name,
                atoms,
                values,
                example,
                axis,
                matches,
                projections,
                compare,
            )
        except (NotImplementedError, ArithmeticError, Unreadable) as error:
            if ordinary and compare:
                raise
            rejected[name] = str(error)
            continue
        if ordinary:
            reference = labels
        changed = None
        if labels is not None and reference is not None:
            changed = int((labels != reference).sum()) / labels.numel()
        error = _rmse(values, labels, reference) if max_value_rmse is not None else None
        size = retained_bytes(d)
        if size > cap:
            rejected[name] = f"needs {size} retained bytes"
        elif max_value_rmse is not None and not error <= max_value_rmse:
            rejected[name] = f"parameter RMSE {error:.6g}"
        elif (
            not ordinary
            and max_label_change is not None
            and max_label_change < 1
            and changed > max_label_change
        ):
            rejected[name] = f"changed {changed:.6g} of labels"
        # No warm calls for a representation that cannot be returned.
        remaining = (
            math.inf if best is None else best.cost(matches, projections) - first
        )
        match, project, taken = (
            (0, 0, 0)
            if name in rejected
            else _warm(d, example, axis, matches, projections, rounds, remaining)
        )
        trial = DictionaryTrial(
            name, size, first, match, project, taken, changed, error
        )
        trials.append(trial)
        if name not in rejected and (
            best is None
            or trial.cost(matches, projections) < best.cost(matches, projections)
        ):
            best, winner = trial, d
        del d
    if best is None:
        raise ValueError(f"no eligible dictionary: {rejected}")
    return DictionaryPlan(
        winner, best, tuple(trials), rejected, perf_counter_ns() - begin
    )
