"""Reproducible CPU input sizes near the byte thresholds discussed in #412.

Fixed thresholds follow #404 c504bc1d runtime/cuda/lines/any.cu. Supplying
cache_bytes models the proposed 1/2, 2, 5/2 private-cache multiples with the
same aggregate 32 MiB budget. These probes are inputs, not route predictions.
"""

import math
from dataclasses import dataclass
from itertools import permutations as reorder

MIB = 1 << 20


def _positive(value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("expected a positive integer")
    return value


def _relation(size, cap):
    return "below" if size < cap else "above" if size > cap else "at"


@dataclass(frozen=True)
class Probe:
    kind: str
    shape: tuple[int, ...]
    parts: int
    workers: int
    scalar_bytes: int
    images: int
    cache_bytes: int | None
    target_bytes: int
    cap_bytes: int
    clears: bool = False
    ordered_planes: bool = False

    @property
    def nominal_bytes(self):
        return math.prod(self.shape) * 2 * self.scalar_bytes * self.images

    @property
    def relation(self):
        """Relative to this worker count's cap, even on a crossed sweep."""
        return _relation(self.nominal_bytes, self.cap_bytes)

    def observe(self, *, footprint_bytes=None, route=None):
        """Attach evidence from an external trace. Absence stays unknown."""
        actual = None
        if footprint_bytes is not None:
            actual = _relation(_positive(footprint_bytes), self.cap_bytes)
        if route is not None and (not isinstance(route, str) or not route.strip()):
            raise ValueError("invalid observed route")
        return {"footprint_bytes": footprint_bytes, "relation": actual, "route": route}


def probes(
    *,
    workers=(4, 8),
    parts=8,
    scalar_bytes=4,
    cache_bytes=None,
    permutations=False,
    images=1,
    clears=False,
    ordered_planes=False,
):
    """Cross each distinct target with every requested worker count.

    scalar_bytes is the size of one real component. Only complex64 is a
    correspondence check for the f32 path in #404. images models simultaneous
    images in the footprint, independently of the number of plan parts.
    ordered_planes models at_once with turns/asked rather than ordinary planes.
    Strip sizing omits eligibility, folds and the parallelism guard.
    """
    _positive(parts)
    _positive(images)
    if _positive(scalar_bytes) not in (4, 8):
        raise ValueError("expected 4 or 8 bytes per real component")
    workers = sorted({_positive(w) for w in workers})
    if not workers:
        raise ValueError("empty worker set")
    if cache_bytes is None:
        strip, plane, box = MIB, 4 * MIB, 5 * MIB
    else:
        cache = _positive(cache_bytes)
        strip, plane, box = cache // 2, 2 * cache, 5 * cache // 2
    if ordered_planes and (clears or parts < 2):
        raise ValueError("ordered planes need independent parts")
    caps = {}
    for w in workers:
        volume = box
        if parts >= 2 and not clears:
            volume = max(box, 32 * MIB // min(parts, w))
        caps[w] = {
            "strip": strip,
            "plane": max(volume, plane) if ordered_planes else plane,
            "volume": volume,
        }

    for kind in ("strip", "plane", "volume"):
        for target in sorted({caps[w][kind] for w in workers}):
            if target < 8 * scalar_bytes * images:
                raise ValueError("cap too small for three positive even extents")
            if kind == "volume":
                tail = (64, 128) if target == box else (128, 128)
            else:
                tail = (512,) if kind == "strip" else (1024,)
            # Shrink the fixed dimensions for small caches. The central even
            # extent need not hit the target exactly. Never label a near miss "at".
            step = 4 * scalar_bytes * images * math.prod(tail)
            while 2 * step > target:
                axis = tail.index(max(tail))
                tail = (*tail[:axis], tail[axis] // 2, *tail[axis + 1 :])
                step //= 2
            center = (target + step // 2) // step
            for offset in (-1, 0, 1):
                shape = (2 * (center + offset), *tail)
                layouts = sorted(set(reorder(shape))) if permutations else [shape]
                for layout in layouts:
                    for w in workers:
                        yield Probe(
                            kind,
                            layout,
                            parts,
                            w,
                            scalar_bytes,
                            images,
                            cache_bytes,
                            target,
                            caps[w][kind],
                            clears,
                            ordered_planes,
                        )
