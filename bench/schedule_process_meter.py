"""Optional NVML accounting for isolated A40 development repeats."""

import os
from contextlib import contextmanager

from bench.schedule_peak_parts import measure


def snapshot(rows, pid):
    """Report aggregates only. Missing own PID and unknown usage stay unknown."""

    def total(entries):
        if any(n is None or n < 0 or n >= 2**63 for n in entries):
            return None
        return sum(entries)

    own = [r.usedGpuMemory for r in rows if r.pid == pid]
    others = [r.usedGpuMemory for r in rows if r.pid != pid]
    return dict(
        own=total(own) if own else None, others=total(others), other_count=len(others)
    )


def account(reading):
    """Split the signed remainder without modifying the original peak."""
    before, after = (reading[k]["processes"] for k in ("before", "after"))

    def change(field):
        if before[field] is None or after[field] is None:
            return None
        return after[field] - before[field]

    own = change("own")
    others = change("others")
    tracked = (
        reading["reserved_delta"] + reading["line_delta"] + reading["cached_delta"]
    )
    return dict(
        own_delta=own,
        other_compute_delta=others,
        own_unexplained=None if own is None else own - tracked,
        device_unexplained=(
            None
            if own is None or others is None
            else reading["driver_taken"] - own - others
        ),
    )


@contextmanager
def process_meter():
    """Pass the yielded meter to schedule_peak_pairs.replay on one GPU.

    Requires nvidia-ml-py and a shared PID namespace with the driver.
    Device lookup and query failures surface instead of returning zero.
    """
    import pynvml as nv
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("need a single visible device")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    if uuid.startswith("MIG-"):
        raise ValueError("need a whole GPU")
    uuid = "GPU-" + uuid.removeprefix("GPU-")
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)

        def processes():
            return snapshot(
                nv.nvmlDeviceGetComputeRunningProcesses(handle), os.getpid()
            )

        def meter(run, x):
            y, reading = measure(run, x, processes=processes)
            return y, dict(reading, **account(reading))

        yield meter
    finally:
        nv.nvmlShutdown()
