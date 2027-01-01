import re
import sqlite3

import pytest

from bench.register_blocks import TARGETS, compare, launches


def sample(threads, regs=88, count=1, gpu=0):
    with sqlite3.connect(":memory:") as db:
        db.execute("create table StringIds(id,value)")
        db.execute("insert into StringIds values(1,'mrlang::kernel')")
        db.execute(
            """create table CUPTI_ACTIVITY_KIND_KERNEL(deviceId,contextId,demangledName,
        registersPerThread,blockX,blockY,blockZ,gridX,gridY,gridZ,staticSharedMemory,dynamicSharedMemory,start,end)"""
        )
        db.executemany(
            "insert into CUPTI_ACTIVITY_KIND_KERNEL "
            "values(?,1,1,?,?,1,1,2,3,4,0,64,5,8)",
            [(gpu, regs, threads)] * count,
        )
        return launches(db, re.compile("mrlang"))


def test_changed_block():
    for bucket in TARGETS:
        report = compare(sample(64, bucket - 6), sample(128, bucket - 6))
        assert set(report["missing"]) == set(TARGETS) - {bucket}
        assert report["rows"][0]["before"][0]["median_ns"] == 3


def test_no_false_credit():
    for other in (sample(64), sample(128, count=2), sample(128, 87), sample(128, 80)):
        assert compare(sample(64), other)["missing"] == list(TARGETS)
    for bad in (None, 0, -1):
        with pytest.raises(ValueError):
            sample(bad)
