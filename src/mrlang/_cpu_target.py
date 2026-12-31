"""Host facts used to qualify CPU measurements. No queries on a kernel call."""

import functools
import hashlib
import json
import os
import platform
from pathlib import Path

import torch

from . import _runtime


def _digest(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:24]


def affinity():
    try:
        return tuple(sorted(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return None


@functools.lru_cache(maxsize=32)
def topology(cpus):
    """Linux L2 domains as seen by this thread, including offline siblings."""
    if not cpus:
        return None
    domains = set()
    for cpu in cpus:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
        try:

            def read(folder, key):
                return (folder / key).read_text().strip()

            records = [
                (read(d, "shared_cpu_list"), read(d, "size"))
                for d in root.glob("index*")
                if read(d, "level") == "2" and read(d, "type") in ("Unified", "Data")
            ]
        except (OSError, UnicodeError):
            return None
        if len(records) != 1:
            return None
        domains.add(records[0])
    return tuple(sorted(domains))


@functools.cache
def _build():
    # AOT code identity comes from the actual loaded artifact set, not
    # whichever C++ compiler happens to be on PATH at deployment time.
    return _digest(
        platform.machine(),
        platform.system(),
        platform.release(),
        platform.libc_ver(),
        torch.__version__,
        torch.__config__.show(),
    )


@functools.lru_cache(maxsize=64)
def _signature(cpus, level, build, libraries, fft, settings):
    return _digest(
        "cpu-target-1", cpus, topology(cpus), level, build, libraries, fft, settings
    )


def calibration(known):
    if not known:
        return None
    # Tuple tables read back as JSON lists. Their calibrations are equal.
    return _digest(
        json.dumps({k: v for k, v in known.items() if k != "when"}, sort_keys=True)
    )


def fft():
    if (
        "cpu" not in _runtime._RUNTIMES
        and not _runtime._file("runtime", "cpu").is_file()
    ):
        return None
    return _runtime.fft_library()


def signature():
    settings = tuple(
        os.environ.get(k)
        for k in (
            "OMP_PROC_BIND",
            "OMP_PLACES",
            "OMP_WAIT_POLICY",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "KMP_BLOCKTIME",
            "GOMP_CPU_AFFINITY",
        )
    )
    return _signature(
        affinity(),
        _runtime.cpu_level(),
        _build(),
        _runtime.identity("cpu"),
        fft(),
        settings,
    )


def wide():
    """Conservative vector cost class for the selected binary, not host peak ISA."""
    return _runtime.cpu_level() in ("x86-64-v3", "x86-64-v4")
