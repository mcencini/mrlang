"""Read files written by the actual wisdom serializer without importing torch."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.schedule_experiment import evaluate_native
from bench.schedule_trace import decision, trace


class NativeTrace(unittest.TestCase):
    def setUp(self):
        self.row = {
            "case": "frozen",
            "level": "plan",
            "parent": "passes",
            "candidates": [
                {"name": "a", "state": "eligible", "peak_bytes": 64},
                {"name": "b", "state": "eligible", "peak_bytes": 128},
                {"name": "c", "state": "not_compiled", "reason": "missing form"},
            ],
            "selected": "a",
            "shortlist": ["a", "b"],
            "trial_ms": {"a": 1.04, "b": 1.0},
            "decision": "memory",
        }

    def test_policy_is_not_timing_error(self):
        samples = {"a": [1.04], "b": [1.0]}
        result = decision(self.row, samples)
        self.assertAlmostEqual(result["time_gap"], 0.04)
        self.assertIsNone(result["selection_loss"])
        timed = decision(self.row | {"decision": "trial"}, samples)
        self.assertAlmostEqual(timed["selection_loss"], 0.04)
        self.assertEqual(timed["ranking_loss"], 0)
        self.assertIsNone(decision(self.row)["time_gap"])

    def test_wrong_result_is_never_ranked(self):
        row = dict(self.row, decision="trial", wrong_results={"b": "wrong image"})
        result = decision(row, {"a": [2], "b": [0.1]})
        self.assertEqual(result["median_ms"], {"a": 2})
        self.assertEqual(result["time_gap"], 0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["trial_ms"], row["trial_ms"])
        bad_pick = decision(dict(row, selected="b"), {"a": [2]})
        self.assertIsNone(bad_pick["time_gap"])
        self.assertIsNone(bad_pick["selection_loss"])
        self.assertTrue(bad_pick["selected_wrong"])
        both = decision(dict(row, wrong_results={"a": "nan", "b": "wrong"}))
        self.assertIsNone(both["ranking_loss"])
        for bad in ({"c": "absent"}, {"b": ""}, ["b"]):
            with self.assertRaises(ValueError):
                decision(dict(row, wrong_results=bad))

    def test_no_retiming_or_pairing_to_a_wrong_winner(self):
        row = dict(self.row, wrong_results={"a": "wrong output"})

        def prepare(name):
            self.assertEqual(name, "b")
            return (
                dict(
                    row,
                    decision="forced",
                    selected=name,
                    trial_ms={},
                    skip_reason="force",
                ),
                lambda: name,
            )

        result = evaluate_native(
            row,
            prepare,
            check=self.assertEqual,
            synchronize=lambda: None,
            clock=iter(range(100)).__next__,
        )
        self.assertNotIn("paired_ratio_to_selected", result)
        self.assertEqual(list(result["evaluation_ms"]), ["b"])

    def test_unrepresentable_product_has_no_plan_name(self):
        row = dict(
            self.row,
            decision="none",
            selected=None,
            trial_ms={},
            shortlist=[],
            skip_reason="no plan",
            candidates=[
                dict(name="", state="not_representable", reason="too many axes")
            ],
        )
        self.assertEqual(decision(row)["missing"], [])

    def test_no_silent_fallback(self):
        asked = []

        def prepare(name):
            asked.append(name)
            forced = dict(
                self.row,
                selected=name,
                decision="forced",
                trial_ms={},
                skip_reason="force",
            )
            return forced, lambda: asked[-1]

        ticks = iter(range(100))
        result = evaluate_native(
            self.row,
            prepare,
            check=self.assertEqual,
            synchronize=lambda: None,
            clock=lambda: next(ticks),
        )
        self.assertEqual(len(asked), 22)
        for offset in range(0, len(asked), 2):
            self.assertCountEqual(asked[offset : offset + 2], ["a", "b"])
        self.assertEqual(result["paired_ratio_to_selected"]["b"]["median"], 1)
        self.assertEqual(result["missing"], [])
        with self.assertRaises(ValueError):
            evaluate_native(
                self.row,
                lambda name: prepare("a"),
                check=self.assertEqual,
                synchronize=lambda: None,
            )

    def test_invalid_decisions(self):
        for change in (
            {"trial_ms": {}},
            {"trial_ms": {"c": 1}},
            {"shortlist": ["a"]},
            {"selected": "c"},
            {"decision": "forced"},
            {"level": "unknown"},
            {"candidates": [{"name": "a", "state": "illegal"}]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                decision(self.row | change)


class TestTrace(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "src/mrlang/_wisdom.py"
        wisdom = runpy.run_path(str(path))
        self.key = wisdom["key"]("host", "v", "choice", (24,), ["a", "b", "c"])
        entry = {
            "machine": "host",
            "what": "choice",
            "predicted_ms": {"a": 2, "b": 2.1, "c": 4},
            "ms": {"a": 1.8, "b": 2},
            "pick": "a",
        }
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "wisdom.json"
            with patch.dict("os.environ", {"MRLANG_WISDOM": str(file)}):
                wisdom["put"]("winners", self.key, entry)
            self.saved = json.loads(file.read_text(encoding="utf-8"))
        self.entry = self.saved["winners"][self.key]

    def test_splits_trials_and_evaluation(self):
        observed = trace(self.saved, self.key)
        self.assertIsNone(observed["winner_vs_timed"])
        self.assertEqual(observed["missing"], ["a", "b", "c"])
        self.assertNotIn("portfolio_loss", observed)
        fresh = {**observed["case"], "evaluation_ms": {"a": [3], "b": [2], "c": [1]}}
        result = trace(self.saved, self.key, fresh)
        self.assertEqual(result["ranking_loss"], 1)
        self.assertEqual(result["winner_vs_timed"], 0.5)
        for field in ("key", "machine", "when"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                trace(self.saved, self.key, {**fresh, field: None})

    def test_same_slot_and_second_different_trial(self):
        self.entry["trial_id"] = "first"
        original = trace(self.saved, self.key)["case"]
        self.entry["trial_id"] = "next"
        with self.assertRaisesRegex(ValueError, "different decision"):
            trace(self.saved, self.key, original | {"evaluation_ms": {}})

    def test_rejects_non_pick_and_broken_records(self):
        for bad in ({"blocks": [32, 1]}, {"pick": "c"}, {"ms": {"x": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trace({"format": 1, "winners": {self.key: self.entry | bad}}, self.key)
        with self.assertRaises(ValueError):
            trace(self.saved | {"format": 2}, self.key)
