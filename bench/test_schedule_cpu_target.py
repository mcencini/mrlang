"""Synthetic topology and ISA evidence for CPU development probes."""

import tempfile
import unittest
from pathlib import Path

from bench.schedule_cpu_target import describe

INFO = """processor : 0
flags : avx avx512f

processor : 1
flags : avx sse2

processor : 3
flags : avx512f
"""


class CPUContext(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def cache(self, cpu, size, siblings, index=2, kind="Unified"):
        path = self.root / f"cpu{cpu}/cache/index{index}"
        path.mkdir(parents=True, exist_ok=True)
        for key, value in dict(
            level="2", type=kind, size=size, shared_cpu_list=siblings
        ).items():
            (path / key).write_text(value + "\n")

    def test_scopes(self):
        self.cache(0, "2M", "0-1")
        self.cache(0, "32K", "0", index=1, kind="Instruction")
        self.cache(1, "2048K", "0,1")
        both = describe({0, 1}, "x86_64", self.root, INFO)
        self.assertEqual(both["cache_bytes"]["value"], 2 << 20)
        self.assertEqual(both["logical_cpus"]["value"], 2)
        self.assertEqual(both["simd_bytes"]["value"], 32)
        self.assertEqual(both["l2_domains"], [dict(shared_cpus=[0, 1], bytes=2 << 20)])
        one = describe({0}, "x86_64", self.root, INFO)
        self.assertEqual(one["l2_domains"], both["l2_domains"])
        self.assertEqual(one["simd_bytes"]["value"], 64)
        self.assertEqual(one["logical_cpus"]["value"], 1)

    def test_heterogeneous_missing_or_inconsistent(self):
        self.cache(0, "1M", "0")
        for size, members in (
            ("2M", "1"),
            ("1M", "0-1"),
            ("1M", "0"),
            ("1M", "1-0"),
            ("bad", "1"),
        ):
            with self.subTest(size=size, members=members):
                self.cache(1, size, members)
                row = describe({0, 1}, "x86_64", self.root, INFO)
                self.assertIsNone(row["cache_bytes"]["value"])
        row = describe({0, 2}, "x86_64", self.root, INFO)
        self.assertIsNone(row["cache_bytes"]["value"])
        self.assertIsNone(row["simd_bytes"]["value"])
        self.assertIsNone(
            describe(set(), "aarch64", self.root, "")["logical_cpus"]["value"]
        )

    def test_arm_fixed_width_only(self):
        row = describe({2}, "aarch64", self.root, "processor: 2\nFeatures: asimd sve")
        self.assertEqual(row["simd_bytes"]["value"], 16)
        self.assertEqual(row["simd_bytes"]["unit"], "bytes/vector")
        self.assertEqual(row["simd_bytes"]["origin"], "queried")
        self.assertIsNone(
            describe({0}, "unknown", self.root, INFO)["simd_bytes"]["value"]
        )


class CPUQuota(unittest.TestCase):
    def test_nested_limits(self):
        from bench.schedule_cpu_target import _groups, bandwidth, changes, throttling

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            paths = _groups("5:memory:/x\n0::/parent/job", root)
            self.assertEqual(paths, (root / "parent/job", root / "parent", root))
            paths[0].mkdir(parents=True)
            (paths[0] / "cpu.max").write_text("max 50000")
            (paths[1] / "cpu.max").write_text("150000 100000")
            (root / "cpu.max").write_text("100 0")
            self.assertEqual(
                bandwidth(paths),
                [
                    dict(quota_us=None, period_us=50000),
                    dict(quota_us=150000, period_us=100000),
                    None,
                ],
            )
            stats = paths[1] / "cpu.stat"
            stats.write_text("usage_usec 90\nthrottled_usec 20\nnr_throttled 2")
            before = throttling(paths)
            stats.write_text("throttled_usec 60\nnr_throttled 2")
            after = throttling(paths)
            self.assertEqual(
                changes(before, after),
                [{}, dict(throttled_usec=40, nr_throttled=0), {}],
            )
            self.assertEqual(changes(after, before), [{}, dict(nr_throttled=0), {}])

    def test_unknown_and_root(self):
        from bench.schedule_cpu_target import _groups

        root = Path("/sys/fs/cgroup")
        for text in (
            "",
            "1:cpu:/job",
            "0::/../job",
            "0:://job",
            "0::relative",
            "0::/a\n0::/b",
        ):
            self.assertEqual(_groups(text, root), ())
        self.assertEqual(_groups("0::/", root), (root,))
