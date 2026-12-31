"""Offline column ranking and native replay."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bench.schedule_plane_score import HEADER, compare, replay, table


class PlaneScore(unittest.TestCase):
    def test_numeric_cells(self):
        rows = table()
        self.assertEqual(sum(map(len, rows.values())), 22)
        self.assertNotIn("16", rows[256, 256])
        self.assertEqual(rows[64, 384]["8"], 14.3)

    def test_unmeasured(self):
        with self.assertRaises(ValueError):
            compare({"8": 2}, {"4": 1, "8": 2}, "8")
        with self.assertRaises(ValueError):
            compare({"8": 2, "4": 1}, {"8": 2}, "8")
        with self.assertRaises(ValueError):
            compare({"8": 2}, {"8": float("nan")}, "8")

    def test_rule_challenger(self):
        result = compare({"4": 3, "8": 2}, {"4": 1, "6": 2, "8": 3}, "8")
        self.assertEqual(result["rank"], 3)
        self.assertEqual(result["shortlist"], ["4", "8"])
        self.assertEqual(result["loss"], 0.5)

    @unittest.skipUnless(shutil.which("g++"), "needs g++")
    def test_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "score"
            source = Path(__file__).with_name("schedule_plane_score.cpp")
            subprocess.run(
                ["g++", "-std=c++17", "-I", HEADER.parents[2], source, "-o", binary],
                check=True,
            )
            rows = replay(binary)
        self.assertEqual(len(rows), 7)
        for row in rows:
            self.assertLessEqual(len(row["shortlist"]), 2)
            self.assertIn(row["best_observed"], row["shortlist"])
        case = next(r for r in rows if r["n"] == 96)
        self.assertEqual(case["calls"]["16"], 304)
        self.assertEqual(case["calls"]["8"], 592)
