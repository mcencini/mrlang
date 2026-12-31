"""Accounting tests. Native product descriptors run in test_schedule_native."""

import unittest

from bench.schedule_budget import summarize


class Budget(unittest.TestCase):
    def test_paired_ratios_and_tail(self):
        def run(seconds, size, last):
            return dict(
                build_s=seconds,
                bytes=size,
                plan_ns={**{str(i): 10 for i in range(10)}, "z": last},
            )

        before = [run(1, 10, 10), run(10, 10, 10), run(100, 10, 10)]
        after = [run(4, 12, 30), run(10, 12, 40), run(150, 12, 50)]
        stats = summarize(before, after)
        self.assertEqual(stats["build_s"]["ratio"], 1.5)
        self.assertEqual(stats["bytes"]["ratio"], 1.2)
        self.assertEqual(stats["median_ns"]["ratio"], 1)
        self.assertEqual(stats["p95_ns"]["ratio"], 4)
        after[-1]["plan_ns"].pop("z")
        with self.assertRaises(ValueError):
            summarize(before, after)
