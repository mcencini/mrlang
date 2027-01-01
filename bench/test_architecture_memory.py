"""Synthetic CUDA allocation histories, including partial captures."""

import sqlite3

import pytest

from bench.architecture_memory import allocations, inspect


def event(stamp, ptr, size, op=1, gpu=0, pid=99):
    return stamp, pid, gpu, 0, ptr, size, op


def test_overlap():
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS (start,globalPid,deviceId,"
        "contextId,address,bytes,memoryOperationType,memoryKind)"
    )
    db.executemany(
        "INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES(?,?,?,?,?,?,?,3)",
        [event(2, 64, 200), event(1, 32, 12), event(3, 64, 0, 2), event(4, 64, 40)],
    )
    db.execute("INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES(1,99,0,0,32,999,1,1)")
    result = inspect(db)
    assert result["peak_device_allocation_bytes"] == 212
    assert result["peak_ns"] == 2
    assert result["outstanding_device_bytes"] == 52
    db.execute("INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES(1,99,0,0,32,999,1,5)")
    with pytest.raises(ValueError, match="storage kinds"):
        inspect(db)
    db.close()


@pytest.mark.parametrize(
    "bad",
    [
        event(1, 32, 12),
        event(0, 64, 12),
        event(2, 64, 12, 2),
        event(2, 32, 11, 2),
        event(2, 64, 12, 3),
        event(2, 64, 12, gpu=1),
        event(2, 64, 12, pid=98),
        event(2, 32, None),
        event(2, 0, 4),
    ],
)
def test_bad_event(bad):
    with pytest.raises(ValueError):
        allocations([event(1, 32, 12), bad])


def test_empty():
    with pytest.raises(ValueError):
        allocations([])
