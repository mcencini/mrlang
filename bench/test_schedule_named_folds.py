"""Recompute the archived named-fold checks without requiring native kernels."""

import json
import unittest
from pathlib import Path

from bench.schedule_named_folds import CASES
from bench.schedule_trace import decision


class NamedFolds(unittest.TestCase):
    def test_development_records(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/cpu-named-folds.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual([row["case"]["workload"] for row in rows], CASES.keys())
        self.assertEqual(
            len({(r["case"]["runtime"], r["case"]["probe"]) for r in rows}), 1
        )
        repeat = json.loads(path.with_name("cpu-named-folds-repeat.jsonl").read_text())
        first = next(row for row in rows if row["case"]["workload"] == "split")
        self.assertEqual(repeat["case"], dict(first["case"], order_seed=913))
        self.assertEqual(first["case"]["order_seed"], 412)
        self.assertEqual(first["selected"], repeat["selected"])
        self.assertEqual(first["evaluation_ms"].keys(), repeat["evaluation_ms"].keys())
        for row in [*rows, repeat]:
            self.assertEqual(row["selected"], row["candidates"][0]["name"])
            case = row["case"]
            name = case["workload"]
            _, pattern, acquired = CASES[name]
            self.assertEqual(case["pattern"], pattern)
            self.assertEqual(case["acquired"], acquired)
            self.assertEqual(case["threads"], 1)
            folds = {"split": [3, 2], "together": [6]}.get(name, [4])
            self.assertEqual(case["folds"], folds)
            self.assertEqual(case["unfolds"], folds[::-1])
            self.assertEqual(case["grid"]["fold"], 6 if acquired == 1408 else 4)
            self.assertEqual(
                case["operator"], "adjoint" if name.startswith("plane") else "normal"
            )
            audit = decision(row, row["evaluation_ms"])
            self.assertEqual(audit["wrong_results"], {})
            self.assertFalse(audit["missing"])
            self.assertEqual(audit["median_ms"], row["median_ms"])
            self.assertEqual(audit["time_gap"], row["time_gap"])
            self.assertTrue(all(row["refused"].values()))
            for c in row["candidates"]:
                self.assertNotIn(c["name"], row["refused"])
                self.assertLess(c["image_error"], 2e-5)
                self.assertEqual(len(row["evaluation_ms"][c["name"]]), 7)
