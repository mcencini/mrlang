"""Checks on the retained CPU diagnostic and optional matching local build."""

import json
import math
import os
import unittest
from pathlib import Path

from bench import schedule_layout as layout


class PlaneLayout(unittest.TestCase):
    def test_bad_reference(self):
        for error in (math.inf, math.nan, 0.001):
            with self.assertRaises(ArithmeticError):
                layout._check(error)

    def test_recorded_coverage(self):
        path = Path(__file__).parents[1] / "docs/design/data/cpu-layout.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["size"], r["width"]) for r in rows],
            [(n, width) for n in (256, 512) for width in (1, 7, 8)],
        )
        self.assertEqual(len({r["library"] for r in rows}), 1)
        for record in rows:
            self.assertEqual(record["threads"], 1)
            stages = record["stages"]
            self.assertEqual(set(stages), {"whole", "sample", "fft", "expand_sum"})
            for item in stages.values():
                self.assertEqual(len(item["samples_ms"]), 5)
                for t in item["samples_ms"]:
                    self.assertTrue(math.isfinite(t) and t > 0)
            for name in ("whole", "expand_sum"):
                layout._check(stages[name]["max_plane_error"])

    @unittest.skipUnless(
        os.environ.get("MRLANG_TEST_LAYOUT") == "1", "requires native passes"
    )
    def test_small_real_batches(self):
        for width in (1, 7, 8):
            with self.subTest(width=width):
                result = layout.measure(32, width, 1)
                self.assertEqual(result["stages"]["whole"]["parts"], 8)

    def test_chained_coverage(self):
        path = Path(__file__).parents[1] / "docs/design/data/cpu-layout-chain.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual([row["size"] for row in rows], [256, 512])
        for row in rows:
            self.assertEqual(row["width"], 1)
            self.assertEqual(len(row["chain_ms"]), 8)
            self.assertTrue(all(math.isfinite(x) and x > 0 for x in row["chain_ms"]))
            self.assertEqual(len(row["stages"]["whole"]["samples_ms"]), 8)
            layout._check(row["stages"]["expand_sum"]["max_plane_error"])
