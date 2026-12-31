"""Offline resource evidence for a single compiled variant and launch.

These are necessary checks only. An empty list of violations does not certify
launchability, spare registers, occupancy or speed. The caller supplies limits
for this device, pipeline and launch configuration, never a generic GPU.
"""

from dataclasses import dataclass


def integer(value):
    """Integer counts exclude booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Fact:
    value: int | None
    source: str  # e.g. tool version + artifact, query name, or calibration ID
    origin: str

    def __post_init__(self):
        if self.value is not None and (not integer(self.value) or self.value < 0):
            raise ValueError("expected a nonnegative integer or None")
        if not self.source.strip() or self.origin not in {
            "compiled",
            "queried",
            "measured",
            "estimated",
            "declared",
        }:
            raise ValueError("missing source or invalid origin")


# A group is a block (CUDA), workgroup (HIP) or threadgroup (Metal). Memory
# requirements include both static and dynamic allocations, with alignment.
_COMMON = {"workspace": "bytes/plan"}
_GROUP = {"threads": "threads/group", "group_memory": "bytes/group"}
_LIMITS = {
    "cpu": _COMMON,
    "cuda": {**_COMMON, **_GROUP, "registers": "registers/thread"},
    "hip": {**_COMMON, **_GROUP, "vgpr": "VGPR/lane", "sgpr": "SGPR/wave"},
    "metal": {**_COMMON, **_GROUP},
}
_CALIBRATION = {
    "cache_bytes": "bytes/cache domain",
    "cache_bandwidth": "bytes/s/device",
    "memory_bandwidth": "bytes/s/device",
    "launch_ns": "ns/dispatch",
}
_RESIDENCY = {
    "resident_groups": "groups/compute unit",
    "group_bandwidth": "bytes/s/device",
}
_CONTEXT = {
    "cpu": {"simd_bytes": "bytes/vector", "logical_cpus": "logical CPUs/affinity mask"},
    "cuda": {
        "subgroup": "threads/warp",
        "spill_stores": "static bytes/thread",
        "stack_frame": "bytes/thread",
    },
    "hip": {"subgroup": "threads/wave"},
    "metal": {"subgroup": "threads/SIMD group"},
}


def units(backend):
    """Names, units and scopes. max_* denotes an applicable hard bound.

    Record cache level and domain, bandwidth benchmark and the native compute
    unit (e.g. SM or CU) in the source. Residency concerns this group's launch.
    """
    limits = _LIMITS[backend]
    return {
        **limits,
        **{"max_" + k: v for k, v in limits.items()},
        **_CALIBRATION,
        **(_RESIDENCY if backend != "cpu" else {}),
        **_CONTEXT[backend],
    }


def check_limits(backend, facts):
    """Classify each bound. Missing and estimated evidence cannot veto a plan."""
    extra = facts.keys() - units(backend).keys()
    if extra:
        raise ValueError(f"unrecognized {backend} fields: {sorted(extra)}")
    for key in (
        "threads",
        "subgroup",
        "simd_bytes",
        "logical_cpus",
        "memory_bandwidth",
        "group_bandwidth",
        "cache_bandwidth",
    ):
        if key in facts and facts[key].value == 0:
            raise ValueError(f"zero {key}")
    result = {"exceeded": [], "unknown": [], "estimated_over": []}
    for name in _LIMITS[backend]:
        need, cap = facts.get(name), facts.get("max_" + name)
        if any(f is None or f.value is None for f in (need, cap)):
            result["unknown"].append(name)
        elif "estimated" in (need.origin, cap.origin):
            result["unknown"].append(name)
            if need.value > cap.value:
                result["estimated_over"].append(name)
        elif need.value > cap.value:
            result["exceeded"].append(name)
    return result


def from_ptxas(row, source):
    """Consume one tools.machine_code.reported(log)[symbol] mapping (#414).

    That parser defaults absent counters to zero, so a zero does not establish
    that spilling was absent. Its 'spill' counts static stores only. In
    particular the 'shared' SASS instruction count is not group memory usage.
    """
    return {
        key: Fact(None if row.get(column) == 0 else row.get(column), source, "compiled")
        for key, column in (
            ("registers", "registers"),
            ("spill_stores", "spill"),
            ("stack_frame", "frame"),
        )
    }


def evidence_key(
    *,
    backend,
    architecture,
    device,
    compiler,
    flags,
    driver,
    runtime,
    variant,
    calibration,
):
    """Namespace a benchmark record. Include tool versions and a variant digest.

    Append the workload, precision and memory budget for per-case comparisons.
    Preserve flag order. Unknown identities cannot safely share evidence.
    """
    fields = (
        backend,
        architecture,
        device,
        compiler,
        driver,
        runtime,
        variant,
        calibration,
    )
    if backend not in _LIMITS or not isinstance(flags, list | tuple):
        raise ValueError("invalid backend or argument vector")
    if any(not isinstance(x, str) or not x.strip() for x in (*fields, *flags)):
        raise ValueError("incomplete evidence identity")
    return ("resources-v1", *fields, tuple(flags))
