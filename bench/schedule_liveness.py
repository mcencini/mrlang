"""Independent byte accounting for a serial chain of passes (#412).

See runtime/common/compose.h, Maker::parts, arrays/lives. Each intermediate
exists from its producing step through its last consuming step, inclusive.
Coalesce proven in-place steps first, using their enclosing box. Do not model
overlapping parts, unverified input loans or in-flight streams as serial.
This module checks layouts, not whether an in-place operation is legal.
"""

from dataclasses import dataclass

from bench.schedule_resources import integer


@dataclass(frozen=True)
class Allocation:
    """One physical allocation, including any padding. Count views only once."""

    name: str
    first: int
    last: int
    size: int | None  # bytes, unknown if unavailable

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("need a storage identity")
        if not all(integer(i) for i in (self.first, self.last)) or not (
            0 <= self.first <= self.last
        ):
            raise ValueError("invalid step interval")
        if self.size is not None and (not integer(self.size) or self.size < 0):
            raise ValueError("invalid byte count")


def peak(allocations, *, budget=None):
    """Sum simultaneous allocations, relative to a stated baseline.

    Include the whole reserved workspace, not its slices, plus newly allocated
    outputs, copies and auxiliary storage. Give cold and warm runs separate
    timelines. Omit pre-existing storage only for an incremental comparison.
    An unknown allocation prevents certification even when the lower bound fits.
    """
    if budget is not None and (not integer(budget) or budget < 0):
        raise ValueError("invalid budget")
    entries = {}
    for a in allocations:
        if a.name in entries:
            raise ValueError("duplicate storage identity")
        entries[a.name] = a
    unknown = sorted(k for k, a in entries.items() if a.size is None)
    changes = {0: 0}
    for a in entries.values():
        if a.size is not None:
            changes[a.first] = changes.get(a.first, 0) + a.size
            end = a.last + 1
            changes[end] = changes.get(end, 0) - a.size
    live = most = step = 0
    for i, delta in sorted(changes.items()):
        live += delta
        if live > most:
            most, step = live, i
    fits = None
    if budget is not None and (not unknown or most > budget):
        fits = most <= budget
    return dict(
        lower_bound_bytes=most,
        peak_bytes=None if unknown else most,
        first_peak_of_known=step,
        unknown=unknown,
        fits=fits,
    )


def compare(*, output, rules_work, rules_peak, parts_work, hand_peak, work, measured):
    """Contrast the frozen workspace filter with paired warm observations.

    All values in bytes. Use only where the separate kernels are the handmade
    route. The proxy ceiling ignores free-memory and endpoint clamps, so
    exceeding it suffices to prove rejection. Subtract the same new output
    from both peaks. The residual includes padding and everything untraced,
    not just simultaneously live scratch. No causal inference from a delta.
    """
    sizes = (output, rules_work, rules_peak, parts_work, hand_peak, work, measured)
    if not all(integer(x) and x >= 0 for x in sizes):
        raise ValueError("need known byte counts")
    if min(hand_peak, measured, rules_peak) < output:
        raise ValueError("expected a fresh output in every measured peak")
    usual = max(rules_work, parts_work)
    ceiling = usual + max(32 * 2**20, usual // 100)

    def account(scratch, observed):
        # Model only the overlap of a fresh output and the stated workspace.
        model = peak(
            [Allocation("output", 0, 0, output), Allocation("work", 0, 0, scratch)]
        )
        return dict(
            work=scratch,
            peak=observed,
            above_output=observed - output,
            residual=observed - model["peak_bytes"],
        )

    return dict(
        hand=account(parts_work, hand_peak),
        generated=account(work, measured),
        proxy_ceiling=ceiling,
        excluded_by_work=work > ceiling,
        fits_measured=measured <= max(rules_peak, hand_peak),
    )


def chain(sizes, *, offsets=None, alignment=1):
    """Compare first-fit and optimal layouts for distinct adjacent temporaries.

    Each element is a positive byte span. Only consecutive spans overlap in
    time. Sizes are rounded to the allocation quantum, as are both ends of
    the arena. Optional offsets are the observed byte offsets in chain order.
    No array is borrowed from input/output or moved last for that purpose.
    """
    sizes = tuple(sizes)
    if not integer(alignment) or alignment <= 0:
        raise ValueError("invalid allocation quantum")
    if any(not integer(n) or n <= 0 for n in sizes):
        raise ValueError("positive byte counts required")
    spans = [((n + alignment - 1) // alignment) * alignment for n in sizes]
    arrays = [Allocation(str(i), i, i + 1, n) for i, n in enumerate(spans)]
    live = peak(arrays)["peak_bytes"]

    def extent(starts):
        starts = tuple(starts)
        if len(starts) != len(spans):
            raise ValueError("one offset per span required")
        end = 0
        for i, (start, n) in enumerate(zip(starts, spans, strict=True)):
            if not integer(start) or start < 0 or start % alignment:
                raise ValueError("invalid byte offset")
            if i and start < starts[i - 1] + spans[i - 1] and starts[i - 1] < start + n:
                raise ValueError(f"simultaneous storage overlaps at step {i}")
            end = max(end, start + n)
        return end

    # Only the previous array still lives. First-fit goes below it if it fits.
    first = []
    for i, n in enumerate(spans):
        first.append(0 if not i or n <= first[-1] else first[-1] + spans[i - 1])
    # Adjacent lengths sum to at most 'live'. Alternating ends therefore
    # realizes the simultaneous-live lower bound, including for a singleton.
    optimal = [0 if i % 2 == 0 else live - n for i, n in enumerate(spans)]
    return dict(
        first_fit_offsets=first,
        first_fit_bytes=extent(first),
        optimal_offsets=optimal,
        optimal_bytes=extent(optimal),
        observed_bytes=None if offsets is None else extent(offsets),
    )
