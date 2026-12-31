"""Offline checks for measured dictionary reuse traces."""

import itertools
import json
import math
import unittest
from pathlib import Path

from bench.dictionary_reuse import CALLS, crossover, summary


class Crossover(unittest.TestCase):
    def test_strict_until_end(self):
        self.assertEqual(crossover([1, 4, 5, 6], [2, 4, 6, 8]), 3)
        self.assertEqual(crossover([1, 2], [2, 3]), 1)
        self.assertIsNone(crossover([1, 4], [2, 3]))
        with self.assertRaises(ValueError):
            crossover([1, 2], [3])

    def test_median_trace(self):
        record = dict(
            family="toy",
            complex=False,
            cumulative_ms=[
                dict(default=[3, 4], grouped=[2, 5]),
                dict(default=[2, 3], grouped=[1, 4]),
                dict(default=[9, 10], grouped=[2, 6]),
            ],
        )
        result = summary(record)
        self.assertEqual(result["median_crossover"], 2)
        self.assertEqual(result["paired_crossovers"], [2, 2, None])

    def test_records(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-reuse.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["family"], r["complex"]) for r in rows],
            itertools.product(("random", "decays", "cluster"), (False, True)),
        )
        for r in rows:
            self.assertEqual((r["atoms"], r["k"], r["voxels"]), (16384, 32, 256))
            self.assertLess(r["max_scale_error"], 2e-6)
            self.assertEqual(len(summary(r)["paired_crossovers"]), 6)
            for pair in r["cumulative_ms"]:
                self.assertEqual(set(pair), {"default", "grouped"})
                for times in pair.values():
                    self.assertEqual(len(times), CALLS)
                    self.assertTrue(
                        all(
                            lo < hi < math.inf
                            for lo, hi in zip([0] + times[:-1], times, strict=True)
                        )
                    )
