"""CPU context for the #412 development probes.

python -m bench.schedule_cpu_target

Query only CPUs in the calling thread's affinity mask. A cache domain can
contain other CPUs too. Its capacity is neither guaranteed space for a
worker nor a limit on legal schedules.
"""

import json
import os
import platform
import re
from dataclasses import asdict
from pathlib import Path

from bench.schedule_resources import Fact, units


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def _members(text):
    """Linux cpulist, e.g. 0-3,8. Preserve offline or disallowed siblings."""
    cpus = set()
    for part in text.split(","):
        if not re.fullmatch(r"[0-9]+(-[0-9]+)?", part):
            return None
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        if not lo <= hi < 2**20:
            return None
        cpus.update(range(lo, hi + 1))
    return tuple(sorted(cpus))


def _l2(root, cpu):
    found = []
    for path in (root / f"cpu{cpu}" / "cache").glob("index*"):
        if _read(path / "level") != "2" or _read(path / "type") not in (
            "Data",
            "Unified",
        ):
            continue
        members = _members(_read(path / "shared_cpu_list"))
        size = re.fullmatch(r"([1-9][0-9]*)([KMG]?)", _read(path / "size"))
        if not members or cpu not in members or not size:
            return None
        unit = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
        found.append((members, int(size[1]) * unit[size[2]]))
    return found[0] if len(found) == 1 else None


def _simd(text, cpus, arch):
    """Width of a fixed-width floating-point ISA common to this affinity."""
    features = {}
    for block in text.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
        if fields.get("processor", "").isdigit():
            cpu = int(fields["processor"])
            if cpu in features:
                return None
            features[cpu] = set(fields.get("flags", fields.get("Features", "")).split())
    if not cpus or not set(cpus) <= features.keys():
        return None
    common = set.intersection(*(features[c] for c in cpus))
    choices = {
        "x86_64": (("avx512f", 64), ("avx", 32), ("sse2", 16)),
        "aarch64": (("asimd", 16),),
    }
    return next(
        (width for flag, width in choices.get(arch, ()) if flag in common), None
    )


def _fact(name, value, source):
    return dict(asdict(Fact(value, source, "queried")), unit=units("cpu")[name])


def describe(cpus, arch, sysfs, cpuinfo):
    domains = {}
    records = {c: _l2(sysfs, c) for c in cpus}
    complete = bool(records)
    for record in records.values():
        if record is None:
            complete = False
            continue
        members, size = record
        if any(records[c] != record for c in members if c in records):
            complete = False
            continue
        domains[members] = size
    sizes = set(domains.values())
    uniform = next(iter(sizes)) if complete and len(sizes) == 1 else None
    return dict(
        architecture=arch,
        affinity=sorted(cpus),
        logical_cpus=_fact("logical_cpus", len(cpus) or None, "sched_getaffinity(0)"),
        simd_bytes=_fact(
            "simd_bytes",
            _simd(cpuinfo, cpus, arch),
            "/proc/cpuinfo common fixed-width ISA",
        ),
        cache_bytes=_fact(
            "cache_bytes", uniform, "sysfs L2 data or unified, uniform across affinity"
        ),
        l2_domains=[
            dict(shared_cpus=list(group), bytes=size)
            for group, size in sorted(domains.items())
        ],
    )


def _groups(membership, root):
    """Visible ancestors, starting from the process cgroup on a v2 mount."""
    lines = [line[3:] for line in membership.splitlines() if line.startswith("0::")]
    if len(lines) != 1 or not lines[0].startswith("/"):
        return ()
    names = lines[0].split("/")[1:] if lines[0] != "/" else []
    if any(name in ("", ".", "..") for name in names):
        return ()
    return tuple(root.joinpath(*names[:i]) for i in range(len(names), -1, -1))


def groups():
    return _groups(_read(Path("/proc/self/cgroup")), Path("/sys/fs/cgroup"))


def bandwidth(paths):
    """Record each visible cpu.max separately, including unknown limits."""
    levels = []
    for path in paths:
        match = re.fullmatch(
            r"(max|[1-9][0-9]*)\s+([1-9][0-9]*)", _read(path / "cpu.max")
        )
        if match is None:
            levels.append(None)
            continue
        quota, period = match.groups()
        levels.append(
            dict(quota_us=None if quota == "max" else int(quota), period_us=int(period))
        )
    return levels


def throttling(paths):
    """Cumulative cgroup counters, including all other workloads in the group."""
    counts = []
    for path in paths:
        values = {}
        for line in _read(path / "cpu.stat").splitlines():
            match = re.fullmatch(r"(nr_throttled|throttled_usec)\s+([0-9]+)", line)
            if match:
                values[match[1]] = int(match[2])
        counts.append(values)
    return counts


def changes(before, after):
    """A missing or reset counter offers no evidence of zero throttling."""
    return [
        {key: b[key] - v for key, v in a.items() if key in b and b[key] >= v}
        for a, b in zip(before, after, strict=True)
    ]


def current():
    try:
        cpus = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        cpus = set()
    result = describe(
        cpus,
        platform.machine(),
        Path("/sys/devices/system/cpu"),
        _read(Path("/proc/cpuinfo")),
    )

    result["cpu_max"] = bandwidth(groups())
    return result


if __name__ == "__main__":
    print(json.dumps(current(), indent=2))
