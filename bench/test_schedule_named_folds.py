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

    def test_worker_controls(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/cpu-fold-workers.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            [(r["case"]["threads"], r["case"]["order_seed"]) for r in rows],
            [(n, s) for n in (1, 4) for s in (412, 913)],
        )
        for row in rows:
            case = row["case"]
            n = case["threads"]
            self.assertEqual(
                case, dict(rows[0]["case"], threads=n, order_seed=case["order_seed"])
            )
            self.assertEqual(case["folds"], [3, 2])
            self.assertEqual(case["unfolds"], [2, 3])
            self.assertEqual(case["acquired"], 1408)
            control = row["automatic"]
            first = row["candidates"][0]
            self.assertEqual(first["name"], row["selected"])
            for key in ("parts", "passes", "launches", "moved_bytes", "work_bytes"):
                self.assertEqual(control[key], first[key])
            self.assertEqual(control["work_bytes"], (2112 if n == 1 else 4224) * 1024)
            self.assertEqual(len(control["ms"]), 7)
            self.assertTrue(all(x > 0 for x in control["ms"]))
            self.assertLess(control["image_error"], 2e-5)
            audit = decision(row, row["evaluation_ms"])
            self.assertFalse(audit["wrong_results"])
            self.assertFalse(audit["missing"])
            self.assertEqual(len(row["candidates"]), 8 if n == 1 else 7)
            self.assertEqual(len(row["refused"]), 5 if n == 1 else 6)
            fits = []
            for candidate in row["candidates"]:
                name = candidate["name"]
                self.assertNotIn(name, row["refused"])
                self.assertLess(candidate["image_error"], 2e-5)
                self.assertEqual(len(row["evaluation_ms"][name]), len(control["ms"]))
                if candidate["work_bytes"] <= control["work_bytes"]:
                    fits.append(name)
            self.assertEqual(len(fits), 1 if n == 1 else 2)
            self.assertTrue(all(name.endswith(" / strips") for name in fits))

    def test_partial_and_regular_limits(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/cpu-fold-limits.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            [
                (r["case"]["workload"], r["case"]["threads"], r["case"]["order_seed"])
                for r in rows
            ],
            [
                (k, n, s)
                for k in ("pf48", "together")
                for n in (1, 4)
                for s in (412, 913)
            ],
        )
        self.assertEqual(
            len({(r["case"]["runtime"], r["case"]["probe"]) for r in rows}), 1
        )
        for row in rows:
            case = row["case"]
            n = case["threads"]
            pf = case["workload"] == "pf48"
            self.assertEqual(case["pattern"], "explicit")
            self.assertEqual(case["operator"], "normal")
            self.assertEqual(case["shape"], [48, 96, 96] if pf else [66, 128, 128])
            self.assertEqual(case["folds"], [4] if pf else [6])
            self.assertEqual(case["unfolds"], case["folds"])
            self.assertEqual(case["acquired"], 864 if pf else 1408)
            control = row["automatic"]
            self.assertEqual(control["work_bytes"], (288 * n if pf else 0) * 1024)
            self.assertEqual(len(control["ms"]), 7)
            self.assertTrue(all(x > 0 for x in control["ms"]))
            self.assertLess(control["image_error"], 2e-5)
            first = row["candidates"][0]
            self.assertEqual(row["selected"], first["name"])
            for key in ("parts", "passes", "launches", "moved_bytes", "work_bytes"):
                self.assertEqual(control[key], first[key])
            audit = decision(row, row["evaluation_ms"])
            self.assertFalse(audit["wrong_results"])
            self.assertFalse(audit["missing"])
            self.assertEqual(len(row["candidates"]), 9 if pf else 5)
            self.assertEqual(len(row["refused"]), 4 if pf else 7)
            fits = []
            for candidate in row["candidates"]:
                name = candidate["name"]
                self.assertNotIn(name, row["refused"])
                self.assertLess(candidate["image_error"], 2e-5)
                self.assertEqual(len(row["evaluation_ms"][name]), len(control["ms"]))
                if candidate["work_bytes"] <= control["work_bytes"]:
                    fits.append(name.split(" / ")[-1])
            expected = ["passes"]
            if pf:
                expected = ["strips", "slabs", "strips"] + (
                    ["passes"] * 2 if n == 4 else []
                )
            self.assertCountEqual(fits, expected)
